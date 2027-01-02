import hashlib
import sys
import json
import time
from pathlib import Path
import cv2
from PIL import Image
from .manual import CUSTOM_MODES, CUSTOM_TYPES, custom_region, new_strokes, strokes_from_editor, to_bgr
from .config import OUT_DIR
from .split import auto_cut, merge_pieces, renumber_groups, split_bubble
from .classic import bubble_at
from .fonts import find_font, list_fonts
from .detect import REGISTRY, detect
from .ai import get_ai
from .ocr import get_ocr, jp_lines, ocr_available, ocr_bubbles, read_any
from .hardware import hardware_report
from .preview import preview
from .render import render




ADJ_DEFAULT = {"dx": 0, "dy": 0, "scale": 1.0, "spacing": 1.0, "angle": 0, "pad": 0.0,
               "color": "black", "outline": "auto", "fill": False}


ALREADY_USED = "Those red lines were already used. Draw a new one (or press Undo in the drawing box first)."


def launch_ui(share=False):
    print("Starting the web version: loading the page tools...", flush=True)
    import gradio as gr
    print("Building the page...", flush=True)

    def warn(message):
        print("warning:", message, file=sys.stderr)  # so that it reaches the log file
        gr.Warning(message)

    DETECTORS = {label: name for name, (label, _) in REGISTRY.items()}
    skip = getattr(gr, "skip", gr.update)

    def table_rows(bubbles, old_rows=None):
        en = {}
        for r in old_rows or []:
            try:
                en[int(float(r[0]))] = "" if r[3] is None or r[3] != r[3] else str(r[3])
            except (ValueError, TypeError, IndexError):
                pass
        return [[b["id"], b.get("kind", "bubble")
                 + (f" part {b['part']}/{b['parts']}" if b.get("group") is not None and b.get("parts") else "")
                 + ("" if b.get("active", True) else " (off)"),
                 b.get("jp", ""), en.get(b["id"], b.get("en", ""))] for b in bubbles]

    def show(bgr, bubbles):
        return cv2.cvtColor(preview(bgr, bubbles), cv2.COLOR_BGR2RGB)

    def pickers(bubbles, keep=None):
        """Refresh the 'bubbles in use' checkboxes and the 'adjust' dropdown."""
        ids = [str(b["id"]) for b in bubbles]
        on = [str(b["id"]) for b in bubbles if b.get("active", True)]
        pick = keep if keep in ids else (ids[0] if ids else None)
        return (gr.CheckboxGroup(choices=ids, value=on), gr.Dropdown(choices=ids, value=pick),
                gr.Dropdown(choices=ids, value=pick))

    def find(bubbles, pick):
        return next((b for b in bubbles or [] if str(b["id"]) == str(pick)), None)

    # ---------------- detect / read ----------------
    def do_detect(img, det_name, conf):
        if img is None:
            raise gr.Error("Upload a page first.")
        t = time.time()
        bgr = to_bgr(img)
        try:
            bubbles = detect(bgr, detector=DETECTORS[det_name], conf=conf)
        except RuntimeError as e:  # AI picked but not installed / model missing: carry on with the classic detector
            warn(f"{e}\n\nUsing the classic detector for this page instead.")
            bubbles = detect(bgr, detector="classic")
        print(f"Found {len(bubbles)} bubbles in {time.time() - t:.2f}s")
        return (show(bgr, bubbles), table_rows(bubbles), bubbles, "", *pickers(bubbles))

    def do_ocr(img, use_ocr, bubbles, rows, progress=gr.Progress()):
        if not use_ocr or not bubbles:
            return skip(), skip(), skip()
        t = time.time()
        try:
            progress(0, desc="Loading the Japanese reading model (only slow the first time)...")
            ocr_bubbles(to_bgr(img), bubbles, progress)
        except RuntimeError as e:
            raise gr.Error(str(e))
        print(f"Read {len(bubbles)} bubbles in {time.time() - t:.1f}s")
        return table_rows(bubbles, rows), bubbles, jp_lines(bubbles)

    # ---------------- add / remove / deselect ----------------
    def add_bubble(bgr, b, bubbles, rows, use_ocr):
        bubbles = list(bubbles or [])
        b["id"] = max([c["id"] for c in bubbles], default=0) + 1
        if use_ocr and ocr_available():
            try:
                ocr_bubbles(bgr, [b])
            except RuntimeError:
                pass
        bubbles.append(b)
        return (show(bgr, bubbles), table_rows(bubbles, rows), bubbles, jp_lines(bubbles),
                *pickers(bubbles, str(b["id"])))

    def soft(msg, n):
        """Show a quiet warning and leave every box as it is (a hard error would blank them all)."""
        warn(msg)
        return tuple(skip() for _ in range(n))

    def do_add_click(img, bubbles, rows, use_ocr, evt: gr.SelectData):
        if img is None:
            return soft("Upload a page first.", 7)
        bgr = to_bgr(img)
        b = bubble_at(bgr, evt.index[0], evt.index[1])
        if b is None:
            return soft("No closed white bubble there. Use the drawing box below to draw around it instead.", 7)
        return add_bubble(bgr, b, bubbles, rows, use_ocr)

    def do_add_drawn(img, drawn, mode, ttype, bubbles, rows, use_ocr, used):
        if img is None:
            return soft("Upload a page first.", 8)
        bgr = to_bgr(img)
        mask = strokes_from_editor(drawn, bgr.shape[:2])
        new = new_strokes(mask, used)
        if mask is not None and mask.any() and not new.any():
            return soft(ALREADY_USED, 8)
        try:
            b = custom_region(bgr, new, mode, ttype)
        except ValueError as e:
            return soft(str(e), 8)
        return (*add_bubble(bgr, b, bubbles, rows, use_ocr), mask)  # last item: these lines are now used

    def do_remove(img, ids_text, bubbles, rows):
        if img is None or not bubbles:
            raise gr.Error("Detect bubbles first.")
        ids = {int(t) for t in ids_text.replace(",", " ").split() if t.strip().isdigit()}
        bubbles = [b for b in bubbles if b["id"] not in ids]
        renumber_groups(bubbles)
        return (show(to_bgr(img), bubbles), table_rows(bubbles, rows), bubbles, jp_lines(bubbles), "",
                *pickers(bubbles))

    def do_set_active(img, ids, bubbles, rows):
        if img is None or not bubbles:
            return skip(), skip(), skip()
        on = set(ids or [])
        for b in bubbles:
            b["active"] = str(b["id"]) in on
        return show(to_bgr(img), bubbles), table_rows(bubbles, rows), bubbles

    def do_all(img, bubbles, rows, value):
        if img is None or not bubbles:
            return skip(), skip(), skip(), skip()
        for b in bubbles:
            b["active"] = value
        return (show(to_bgr(img), bubbles), table_rows(bubbles, rows), bubbles,
                gr.CheckboxGroup(value=[str(b["id"]) for b in bubbles if value]))

    # ---------------- split a joined bubble ----------------
    def do_split(img, drawn, pick, bubbles, rows, use_ocr, used, auto):
        if img is None or not bubbles:
            return soft("Detect bubbles first.", 8)
        b = find(bubbles, pick)
        if b is None:
            return soft("Pick the bubble to split.", 8)
        bgr = to_bgr(img)
        how = "your line"
        try:
            if auto:
                cut, how = auto_cut(bgr, b)
                if cut is None:
                    raise ValueError("I couldn't find where these bubbles join. Draw a line across the bubble "
                                     "where it should be cut (in the drawing box), then press "
                                     "'Split along my line'.")
            else:
                mask = strokes_from_editor(drawn, bgr.shape[:2])
                cut = new_strokes(mask, used)
                if mask is not None and mask.any() and not cut.any():
                    raise ValueError(ALREADY_USED)
                if cut is None or not cut.any():
                    raise ValueError("Draw a line across the bubble first (in the drawing box), "
                                     "from one side of the bubble to the other.")
            parts = split_bubble(bgr, b, cut, max(c["id"] for c in bubbles) + 1)
        except ValueError as e:
            return soft(str(e), 8)
        if use_ocr and ocr_available():  # each half is read on its own
            try:
                ocr_bubbles(bgr, parts)
            except RuntimeError:
                pass
        i = bubbles.index(b)
        bubbles = bubbles[:i] + parts + bubbles[i + 1:]
        renumber_groups(bubbles)
        gr.Info(f"Split into {len(parts)} using {how}. Not right? Press 'Undo split' and draw your own line.")
        return (show(bgr, bubbles), table_rows(bubbles, rows), bubbles, jp_lines(bubbles),
                *pickers(bubbles, str(parts[0]["id"])), used if auto else mask)

    def do_merge(img, pick, bubbles, rows):
        if img is None or not bubbles:
            return soft("Detect bubbles first.", 7)
        b = find(bubbles, pick)
        if b is None or b.get("group") is None:
            return soft("Pick one half of a split bubble to join it back.", 7)
        members = [m for m in bubbles if m.get("group") == b["group"]]
        merged = merge_pieces(members)
        i = bubbles.index(members[0])
        bubbles = [m for m in bubbles if m.get("group") != b["group"]]
        bubbles.insert(i, merged)
        bgr = to_bgr(img)
        if ocr_available():
            try:
                ocr_bubbles(bgr, [merged])
            except RuntimeError:
                pass
        renumber_groups(bubbles)
        return (show(bgr, bubbles), table_rows(bubbles, rows), bubbles, jp_lines(bubbles),
                *pickers(bubbles, str(merged["id"])))

    # ---------------- render ----------------
    def do_render(img, rows, bubbles, upper, font_file, fill_all):
        if img is None or not bubbles:
            raise gr.Error("Upload a page and press 'Detect bubbles' first.")
        en = {}
        for r in rows or []:
            try:
                en[int(float(r[0]))] = "" if r[3] is None or r[3] != r[3] else str(r[3])
            except (ValueError, TypeError, IndexError):
                pass
        for b in bubbles:
            b["en"] = en.get(b["id"], "")
        t = time.time()
        bgr = to_bgr(img)
        out = render(bgr, bubbles, font_file, upper, fill_all)
        OUT_DIR.mkdir(exist_ok=True)
        dest = OUT_DIR / f"page_{hashlib.sha1(bgr.tobytes()).hexdigest()[:10]}.png"  # same page, same file
        out.save(dest)
        print(f"Rendered in {time.time() - t:.2f}s, saved {dest}")
        return out

    # ---------------- adjust text placement ----------------
    def load_adj(pick, bubbles):
        a = {**ADJ_DEFAULT, **((find(bubbles, pick) or {}).get("adj") or {})}
        return (a["dx"], a["dy"], round(a["scale"] * 100), round(a["spacing"] * 100), a["angle"],
                round(a["pad"] * 100), a["color"], a["outline"], bool(a["fill"]))

    def do_adjust(pick, dx, dy, scale, spacing, angle, pad, color, outline, one_fill,
                  bubbles, img, rows, upper, font_file, fill_all):
        b = find(bubbles, pick)
        if b is None:
            raise gr.Error("Detect bubbles first, then pick a bubble to adjust.")
        b["adj"] = {"dx": dx, "dy": dy, "scale": scale / 100, "spacing": spacing / 100, "angle": angle,
                    "pad": pad / 100, "color": color, "outline": outline, "fill": bool(one_fill)}
        return bubbles, do_render(img, rows, bubbles, upper, font_file, fill_all)

    def do_reset_adj(pick, bubbles, img, rows, upper, font_file, fill_all):
        b = find(bubbles, pick)
        if b is None:
            raise gr.Error("Pick a bubble first.")
        b.pop("adj", None)
        return (bubbles, do_render(img, rows, bubbles, upper, font_file, fill_all),
                *load_adj(pick, bubbles))

    # ---------------- projects ----------------
    def do_save(bubbles, rows):
        if not bubbles:
            raise gr.Error("Nothing to save yet.")
        en = {}
        for r in rows or []:
            try:
                en[int(float(r[0]))] = "" if r[3] is None or r[3] != r[3] else str(r[3])
            except (ValueError, TypeError, IndexError):
                pass
        for b in bubbles:
            b["en"] = en.get(b["id"], b.get("en", ""))
        OUT_DIR.mkdir(exist_ok=True)
        dest = OUT_DIR / f"project_{time.strftime('%Y%m%d_%H%M%S')}.json"
        dest.write_text(json.dumps({"bubbles": bubbles}, ensure_ascii=False, indent=1), encoding="utf-8")
        return str(dest)

    def do_load(file, img):
        if not file:
            return skip(), skip(), skip(), skip(), skip(), skip(), skip()
        path = file if isinstance(file, str) else getattr(file, "name", str(file))
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            bubbles = data["bubbles"] if isinstance(data, dict) else data
            for k, b in enumerate(bubbles, 1):
                b.setdefault("id", k)
        except Exception as e:
            raise gr.Error(f"Could not read that project file: {e}")
        prev = show(to_bgr(img), bubbles) if img is not None else skip()
        return (prev, table_rows(bubbles), bubbles, jp_lines(bubbles), *pickers(bubbles))

    def copy_box(label):
        try:
            return gr.Textbox(label=label, lines=6, buttons=["copy"], interactive=False)
        except TypeError:  # older gradio versions
            return gr.Textbox(label=label, lines=6, show_copy_button=True, interactive=False)

    with gr.Blocks(title="mangatool") as demo:
        gr.Markdown("**1** upload a page → **2** detect → **3** fix the boxes (deselect wrong ones, draw missed "
                    "ones) → **4** type English → **5** render → **6** nudge any text that sits wrong.")
        panel = gr.Markdown("```\nChecking what is installed...\n```")
        # filled in after the page opens: this check loads PyTorch, which can be slow
        demo.load(lambda: "```\n" + hardware_report() + "\n```", None, panel)
        with gr.Row():
            page = gr.Image(label="Page", type="numpy", format="png")
            prev = gr.Image(label="Detected bubbles (grey = deselected). You can also click inside a missed bubble.",
                            interactive=False, format="png")
        with gr.Row():
            det = gr.Dropdown(list(DETECTORS), value="Auto (AI if available)", label="Detector")
            conf = gr.Slider(0.1, 0.9, value=0.35, step=0.05,
                             label="AI confidence (lower = finds more, higher = fewer mistakes)")
            ocr = gr.Checkbox(value=ocr_available(),
                              label="Read the Japanese (needs: python mangatool.py setup --ocr)")
        detect_btn = gr.Button("1. Detect bubbles")

        with gr.Accordion("Fix the boxes: deselect wrong ones, remove, or draw a missed one", open=True):
            active = gr.CheckboxGroup(choices=[], label="Bubbles in use. Untick a number to deselect that "
                                      "detected bubble: it is skipped when rendering and drawn grey.")
            with gr.Row():
                all_btn = gr.Button("Select all")
                none_btn = gr.Button("Select none")
            with gr.Row():
                remove_ids = gr.Textbox(label="Or delete for good: bubble numbers (e.g. 2, 7)", scale=4)
                remove_btn = gr.Button("Delete", scale=1)
            gr.Markdown("**Add a bubble the detector missed.** Paint on the page below with the brush: "
                        "**tap** inside the bubble, **scribble** over its text, or **draw a closed outline** "
                        "around it (a small gap is fine). Then press *Add*. Red lines you have used stay visible and are "
                        "ignored from then on; **Undo** or the eraser removes them.")
            editor = gr.ImageEditor(label="Draw here", elem_id="draw-box", type="numpy", sources=[], transforms=[], format="png",
                                    brush=gr.Brush(default_size=8, colors=["#ff0000"], default_color="#ff0000",
                                                   color_mode="fixed"))
            with gr.Row():
                mode = gr.Dropdown(CUSTOM_MODES, value="Auto", label="What I drew")
                ttype = gr.Dropdown(CUSTOM_TYPES, value="Auto", label="Text type")
                add_btn = gr.Button("Add this bubble", variant="primary")
            gr.Markdown("**Two bubbles stuck together?** Each half needs its own spot for the English. Pick the "
                        "bubble, then press *Auto split* (it finds the pinched neck), or draw a line across it in the "
                        "box above and press *Split along my line*. Each half then gets its own row. Type the English "
                        "for each half, **or** type the whole sentence in the first half with **|** where it should "
                        "break (leave the other half empty), e.g. `Huh? | I don't need it.`")
            with gr.Row():
                split_pick = gr.Dropdown(choices=[], label="Bubble to split")
                auto_split_btn = gr.Button("Auto split")
                line_split_btn = gr.Button("Split along my line")
                merge_btn = gr.Button("Undo split (join the halves back)")

        table = gr.Dataframe(headers=["bubble", "type", "japanese", "english"], type="array",
                             datatype=["number", "str", "str", "str"], interactive=True,
                             label="Type your translation in the english column (empty = untouched, - = never touch)")
        jp_box = copy_box("Japanese text - copy it from here")
        with gr.Row():
            upper = gr.Checkbox(value=True, label="UPPERCASE")
            fill = gr.Checkbox(value=False, label="Erase whole bubble (also clears bubbles whose English is empty; type - to skip a bubble)")
            with gr.Column():
                first = find_font()  # may download the free font on the very first run
                choices = [(p.stem.replace("_", " "), str(p)) for p in list_fonts()] or [(Path(first).stem, first)]
                font_pick = gr.Dropdown(choices, value=first, label="Font")
                font = gr.File(label="Add another font (.ttf/.otf, optional)", type="filepath")
        render_btn = gr.Button("2. Render page", variant="primary")

        with gr.Accordion("Adjust text placement: pick a bubble, drag a slider, the page re-renders when you let go",
                          open=False):
            adj_pick = gr.Dropdown(choices=[], label="Bubble to adjust")
            with gr.Row():
                dx = gr.Slider(-300, 300, value=0, step=1, label="Move left / right (px)")
                dy = gr.Slider(-300, 300, value=0, step=1, label="Move up / down (px)")
                scale = gr.Slider(40, 200, value=100, step=1, label="Text size (%)")
            with gr.Row():
                spacing = gr.Slider(60, 160, value=100, step=1, label="Line spacing (%)")
                angle = gr.Slider(-45, 45, value=0, step=1, label="Rotate (degrees)")
                pad = gr.Slider(0, 40, value=0, step=1, label="Extra space around the text (%)")
            with gr.Row():
                color = gr.Radio(["black", "white"], value="black", label="Text colour")
                outline = gr.Radio(["auto", "on", "off"], value="auto", label="Text outline")
                one_fill = gr.Checkbox(value=False, label="Erase this whole bubble (if old text is left behind)")
                reset_btn = gr.Button("Reset this bubble")

        result = gr.Image(label="Output (PNG, lossless; also saved in the output folder)", interactive=False,
                          format="png")
        with gr.Row():
            save_btn = gr.Button("Save project (boxes, text, adjustments)")
            saved = gr.File(label="Project file", interactive=False)
            loaded = gr.File(label="Load a project (upload the same page first)", type="filepath")

        with gr.Accordion("Read any text: floating text, sound effects, anything outside a bubble", open=False):
            gr.Markdown("Snip just the text (Windows: **Win + Shift + S**), click the box below and press "
                        "**Ctrl + V** to paste it, or upload a crop. One piece of text per crop reads best.")
            crop = gr.Image(label="Cropped text", type="numpy", sources=["upload", "clipboard"], format="png")
            read_btn = gr.Button("Read this text")
            read_out = copy_box("Japanese - several attempts, the right one may be any of them")

        def do_read(img):
            if img is None:
                raise gr.Error("Paste or upload a crop first.")
            try:
                return read_any(Image.fromarray(img))
            except RuntimeError as e:
                raise gr.Error(str(e))

        read_btn.click(do_read, [crop], read_out)
        state = gr.State([])
        # Red lines already turned into a bubble or a cut. The drawing box is never written to after a
        # page is loaded: doing that left it "loading" for ever or lost the next line.
        used_lines = gr.State(None)
        boxes = [prev, table, state, jp_box, active, adj_pick, split_pick]  # what every add / remove / detect refreshes
        adj_in = [adj_pick, dx, dy, scale, spacing, angle, pad, color, outline, one_fill]
        render_in = [state, page, table, upper, font_pick, fill]
        adj_vals = [dx, dy, scale, spacing, angle, pad, color, outline, one_fill]

        page.change(lambda img: (img, None), page, [editor, used_lines])  # the drawing box shows the page
        detect_btn.click(do_detect, [page, det, conf], boxes).then(
            do_ocr, [page, ocr, state, table], [table, state, jp_box])
        prev.select(do_add_click, [page, state, table, ocr], boxes)
        add_btn.click(do_add_drawn, [page, editor, mode, ttype, state, table, ocr, used_lines], boxes + [used_lines])
        remove_btn.click(do_remove, [page, remove_ids, state, table], [prev, table, state, jp_box, remove_ids,
                                                                      active, adj_pick, split_pick])
        split_in = [page, editor, split_pick, state, table, ocr, used_lines]
        auto_split_btn.click(lambda *a: do_split(*a, True), split_in, boxes + [used_lines], api_name="auto_split")
        line_split_btn.click(lambda *a: do_split(*a, False), split_in, boxes + [used_lines], api_name="line_split")
        merge_btn.click(do_merge, [page, split_pick, state, table], boxes, api_name="merge_split")
        active.input(do_set_active, [page, active, state, table], [prev, table, state])
        all_btn.click(lambda i, b, r: do_all(i, b, r, True), [page, state, table], [prev, table, state, active])
        none_btn.click(lambda i, b, r: do_all(i, b, r, False), [page, state, table], [prev, table, state, active])
        def add_font(path):
            if not path:
                return skip()
            extra = (Path(path).stem.replace("_", " "), path)
            return gr.Dropdown(choices=choices + [extra], value=path)

        font.change(add_font, font, font_pick)
        render_btn.click(do_render, [page, table, state, upper, font_pick, fill], result)
        adj_pick.change(load_adj, [adj_pick, state], adj_vals)
        for sl in (dx, dy, scale, spacing, angle, pad):  # slider: re-render when you let go
            sl.release(do_adjust, adj_in + render_in, [state, result])
        for ctl in (color, outline, one_fill):
            ctl.input(do_adjust, adj_in + render_in, [state, result])
        reset_btn.click(do_reset_adj, [adj_pick, state, page, table, upper, font_pick, fill],
                        [state, result] + adj_vals)
        save_btn.click(do_save, [state, table], saved)
        loaded.upload(do_load, [loaded, page], [prev, table, state, jp_box, active, adj_pick, split_pick])

    # the models load when first used, so the page opens sooner
    OUT_DIR.mkdir(exist_ok=True)
    demo.launch(share=share, inbrowser=True, allowed_paths=[str(OUT_DIR.resolve())])  # lets the project file be downloaded
