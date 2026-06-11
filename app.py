import customtkinter as ctk
from tkinter import filedialog, messagebox
import threading
import json
import os
import re
import time
import subprocess
import numpy as np
import soundfile as sf

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SETTINGS_PATH = r"C:\Users\Jamal\Desktop\HerrPfoten\tts_settings.json"
DEFAULT_REF_AUDIO = r"C:\Users\Jamal\Desktop\HerrPfoten\Repo\MoneyPrinterTurbo\herr_pfoten.mp3"
DEFAULT_OUTPUT = r"C:\Users\Jamal\Desktop\HerrPfoten\herr_pfoten_output.wav"

DEFAULT_SETTINGS = {
    "exaggeration": 0.75,
    "cfg_weight": 0.2,
    "temperature": 0.8,
    "kurze_pause": 0.4,
    "lange_pause": 0.8,
    "ref_audio": DEFAULT_REF_AUDIO,
    "output_path": DEFAULT_OUTPUT,
    "last_text": "",
}

TAG_RE = re.compile(
    r"^\[exp:([\d.]+)\]\[cfg:([\d.]+)\]\[temp:([\d.]+)\]\[pause:([\d.]+)\]\s*$"
)

_model = None


def get_model():
    global _model
    if _model is None:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        _model = ChatterboxMultilingualTTS.from_pretrained()
    return _model


def parse_chunks(text, global_settings):
    raw_blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    chunks = []
    for block in raw_blocks:
        lines = block.splitlines()
        m = TAG_RE.match(lines[-1].strip()) if lines else None
        if m:
            chunk_text = "\n".join(lines[:-1]).strip()
            exp   = float(m.group(1))
            cfg   = float(m.group(2))
            temp  = float(m.group(3))
            pause = float(m.group(4))
            has_tags = True
        else:
            chunk_text = block
            exp   = global_settings["exaggeration"]
            cfg   = global_settings["cfg_weight"]
            temp  = global_settings["temperature"]
            pause = global_settings["kurze_pause"]
            has_tags = False

        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "exaggeration": exp,
                "cfg_weight": cfg,
                "temperature": temp,
                "pause": pause,
                "has_tags": has_tags,
            })
    return chunks


def silence(sr, seconds):
    return np.zeros(int(sr * seconds), dtype=np.float32)


def generate_audio(text, settings, progress_cb, status_cb, cancel_flag):
    chunks = parse_chunks(text, settings)
    if not chunks:
        return None, None

    model = get_model()
    ref = settings["ref_audio"]
    sr = 24000
    parts = []
    total = len(chunks)

    for i, c in enumerate(chunks):
        if cancel_flag():
            return None, None

        preview = c["text"][:60].replace("\n", " ")
        if len(c["text"]) > 60:
            preview += "..."
        status_cb(f"Abschnitt {i + 1} von {total}: {preview}")
        progress_cb(int(i / total * 100))

        wav = model.generate(
            c["text"],
            language_id="de",
            audio_prompt_path=ref,
            exaggeration=c["exaggeration"],
            cfg_weight=c["cfg_weight"],
            temperature=c["temperature"],
        )

        if hasattr(wav, "numpy"):
            audio_np = wav.numpy().squeeze()
        elif isinstance(wav, np.ndarray):
            audio_np = wav.squeeze()
        else:
            audio_np = np.array(wav).squeeze()

        parts.append(audio_np.astype(np.float32))
        parts.append(silence(sr, c["pause"]))

    progress_cb(100)
    return np.concatenate(parts), sr


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Herr Pfoten TTS Studio")
        self.geometry("1000x750")
        self.resizable(False, False)

        self.settings = self._load_settings()
        self._cancel_requested = False
        self._is_generating = False

        self._build_ui()
        self._apply_settings()
        self._update_preview()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── persistence ──────────────────────────────────────────────────────────

    def _load_settings(self):
        if os.path.exists(SETTINGS_PATH):
            try:
                with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                s = dict(DEFAULT_SETTINGS)
                s.update(loaded)
                return s
            except Exception:
                pass
        return dict(DEFAULT_SETTINGS)

    def _save_settings(self):
        self.settings["last_text"] = self.text_input.get("1.0", "end-1c")
        try:
            with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _on_close(self):
        self._save_settings()
        self.destroy()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=6)
        self.grid_columnconfigure(1, weight=4)
        self.grid_rowconfigure(0, weight=1)
        self._build_left()
        self._build_right()

    def _build_left(self):
        left = ctk.CTkFrame(self, corner_radius=0)
        left.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)
        left.grid_rowconfigure(1, weight=3)
        left.grid_rowconfigure(3, weight=1)
        left.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            left, text="Skript", font=ctk.CTkFont(size=14, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=10, pady=(10, 2))

        self.text_input = ctk.CTkTextbox(
            left,
            font=ctk.CTkFont(family="Courier New", size=12),
            wrap="word",
        )
        self.text_input.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 4))
        self.text_input.bind("<KeyRelease>", self._on_text_change)

        ctk.CTkLabel(
            left, text="Vorschau", font=ctk.CTkFont(size=12, weight="bold")
        ).grid(row=2, column=0, sticky="w", padx=10, pady=(4, 2))

        self.preview_box = ctk.CTkTextbox(
            left,
            font=ctk.CTkFont(family="Courier New", size=11),
            state="disabled",
            wrap="none",
            fg_color=("gray90", "gray17"),
            height=140,
        )
        self.preview_box.grid(row=3, column=0, sticky="nsew", padx=10, pady=(0, 6))

        self.generate_btn = ctk.CTkButton(
            left,
            text="Generieren",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=44,
            command=self._start_generation,
        )
        self.generate_btn.grid(row=4, column=0, sticky="ew", padx=10, pady=(0, 4))

        # progress (hidden until generation)
        self.progress_frame = ctk.CTkFrame(left, fg_color="transparent")
        self.progress_frame.grid(row=5, column=0, sticky="ew", padx=10, pady=(0, 4))
        self.progress_frame.grid_columnconfigure(0, weight=1)
        self.progress_frame.grid_remove()

        self.progress_bar = ctk.CTkProgressBar(self.progress_frame)
        self.progress_bar.set(0)
        self.progress_bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))

        self.status_label = ctk.CTkLabel(
            self.progress_frame, text="", wraplength=520, justify="left"
        )
        self.status_label.grid(row=1, column=0, sticky="w")

        self.cancel_btn = ctk.CTkButton(
            self.progress_frame,
            text="Abbrechen",
            fg_color="#c0392b",
            hover_color="#922b21",
            command=self._cancel_generation,
        )
        self.cancel_btn.grid(row=2, column=0, sticky="ew", pady=(4, 0))

        # result (hidden until done)
        self.result_frame = ctk.CTkFrame(left, fg_color="transparent")
        self.result_frame.grid(row=6, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.result_frame.grid_columnconfigure(0, weight=1)
        self.result_frame.grid_remove()

        self.success_label = ctk.CTkLabel(
            self.result_frame, text="", text_color="#2ecc71"
        )
        self.success_label.grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            self.result_frame,
            text="Ordner öffnen",
            command=self._open_output_folder,
        ).grid(row=1, column=0, sticky="ew", pady=(4, 0))

    def _build_right(self):
        right = ctk.CTkScrollableFrame(self, corner_radius=0)
        right.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=10)
        right.grid_columnconfigure(0, weight=1)

        def section(text, row):
            ctk.CTkLabel(
                right, text=text, font=ctk.CTkFont(size=13, weight="bold")
            ).grid(row=row, column=0, sticky="w", pady=(14, 4))

        def slider_row(row, label, key, from_, to, step, default):
            f = ctk.CTkFrame(right, fg_color="transparent")
            f.grid(row=row, column=0, sticky="ew", pady=2)
            f.grid_columnconfigure(1, weight=1)
            val_var = ctk.StringVar(value=f"{self.settings.get(key, default):.2f}")
            ctk.CTkLabel(f, text=label, width=170, anchor="w").grid(row=0, column=0, sticky="w")
            ctk.CTkLabel(f, textvariable=val_var, width=42).grid(row=0, column=2, sticky="e", padx=(4, 0))
            sl = ctk.CTkSlider(
                f,
                from_=from_,
                to=to,
                number_of_steps=round((to - from_) / step),
                command=lambda v, k=key, var=val_var: self._on_slider(k, v, var),
            )
            sl.set(self.settings.get(key, default))
            sl.grid(row=0, column=1, sticky="ew", padx=(4, 4))
            return sl

        r = 0
        section("Globale Einstellungen", r); r += 1
        self.sl_exp  = slider_row(r, "Ausdrucksstärke", "exaggeration", 0.25, 2.0, 0.05, 0.75); r += 1
        self.sl_cfg  = slider_row(r, "Sprechtempo",     "cfg_weight",   0.0,  1.0, 0.05, 0.2);  r += 1
        self.sl_temp = slider_row(r, "Natürlichkeit",   "temperature",  0.5,  1.5, 0.05, 0.8);  r += 1
        self.sl_kurz = slider_row(r, "Kurze Pause (s)", "kurze_pause",  0.1,  1.5, 0.1,  0.4);  r += 1
        self.sl_lang = slider_row(r, "Lange Pause (s)", "lange_pause",  0.3,  2.0, 0.1,  0.8);  r += 1

        section("Referenz-Stimme", r); r += 1
        self.ref_var = ctk.StringVar(value=self.settings.get("ref_audio", DEFAULT_REF_AUDIO))
        ref_e = ctk.CTkEntry(right, textvariable=self.ref_var)
        ref_e.grid(row=r, column=0, sticky="ew"); r += 1
        ref_e.bind("<FocusOut>", lambda e: self._sync_path("ref_audio", self.ref_var))
        ctk.CTkButton(right, text="Durchsuchen", command=self._browse_ref).grid(
            row=r, column=0, sticky="ew", pady=(2, 4)
        ); r += 1

        section("Ausgabe", r); r += 1
        self.out_var = ctk.StringVar(value=self.settings.get("output_path", DEFAULT_OUTPUT))
        out_e = ctk.CTkEntry(right, textvariable=self.out_var)
        out_e.grid(row=r, column=0, sticky="ew"); r += 1
        out_e.bind("<FocusOut>", lambda e: self._sync_path("output_path", self.out_var))
        ctk.CTkButton(right, text="Durchsuchen", command=self._browse_output).grid(
            row=r, column=0, sticky="ew", pady=(2, 4)
        ); r += 1

        ctk.CTkButton(
            right,
            text="Einstellungen zurücksetzen",
            fg_color="#7f8c8d",
            hover_color="#626567",
            command=self._reset_settings,
        ).grid(row=r, column=0, sticky="ew", pady=(14, 4))

    # ── event handlers ────────────────────────────────────────────────────────

    def _apply_settings(self):
        last = self.settings.get("last_text", "")
        if last:
            self.text_input.insert("1.0", last)

    def _on_text_change(self, _event=None):
        self._update_preview()
        self.settings["last_text"] = self.text_input.get("1.0", "end-1c")

    def _update_preview(self):
        text = self.text_input.get("1.0", "end-1c")
        chunks = parse_chunks(text, self.settings)
        lines = []
        for i, c in enumerate(chunks):
            snippet = c["text"][:50].replace("\n", " ")
            if len(c["text"]) > 50:
                snippet += "..."
            tag = "" if c["has_tags"] else " (global)"
            lines.append(
                f'Chunk {i+1}: "{snippet}" '
                f'exp:{c["exaggeration"]:.2f} cfg:{c["cfg_weight"]:.2f} '
                f'temp:{c["temperature"]:.2f} pause:{c["pause"]:.1f}s{tag}'
            )
        content = "\n".join(lines) if lines else "Kein Text erkannt."
        self.preview_box.configure(state="normal")
        self.preview_box.delete("1.0", "end")
        self.preview_box.insert("1.0", content)
        self.preview_box.configure(state="disabled")

    def _on_slider(self, key, value, val_var):
        self.settings[key] = round(float(value), 3)
        val_var.set(f"{float(value):.2f}")
        self._update_preview()
        self._save_settings()

    def _sync_path(self, key, var):
        self.settings[key] = var.get()
        self._save_settings()

    def _browse_ref(self):
        path = filedialog.askopenfilename(
            title="Referenz-Audio wählen",
            filetypes=[("Audio", "*.wav *.mp3"), ("Alle", "*.*")],
        )
        if path:
            self.ref_var.set(path)
            self.settings["ref_audio"] = path
            self._save_settings()

    def _browse_output(self):
        path = filedialog.asksaveasfilename(
            title="Ausgabepfad wählen",
            defaultextension=".wav",
            filetypes=[("WAV", "*.wav")],
        )
        if path:
            self.out_var.set(path)
            self.settings["output_path"] = path
            self._save_settings()

    def _reset_settings(self):
        self.settings = dict(DEFAULT_SETTINGS)
        self.sl_exp.set(0.75)
        self.sl_cfg.set(0.2)
        self.sl_temp.set(0.8)
        self.sl_kurz.set(0.4)
        self.sl_lang.set(0.8)
        self.ref_var.set(DEFAULT_REF_AUDIO)
        self.out_var.set(DEFAULT_OUTPUT)
        self._update_preview()
        self._save_settings()

    # ── generation ────────────────────────────────────────────────────────────

    def _start_generation(self):
        if self._is_generating:
            return
        text = self.text_input.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showwarning("Kein Text", "Bitte Text eingeben.")
            return

        self._cancel_requested = False
        self._is_generating = True
        self.generate_btn.configure(state="disabled")
        self.result_frame.grid_remove()
        self.progress_frame.grid()
        self.progress_bar.set(0)
        self.status_label.configure(text="Modell wird geladen...")

        run_settings = dict(self.settings)
        run_settings["ref_audio"] = self.ref_var.get()
        run_settings["output_path"] = self.out_var.get()

        threading.Thread(
            target=self._worker,
            args=(text, run_settings),
            daemon=True,
        ).start()

    def _worker(self, text, settings):
        t0 = time.time()
        try:
            audio, sr = generate_audio(
                text,
                settings,
                progress_cb=self._set_progress,
                status_cb=self._set_status,
                cancel_flag=lambda: self._cancel_requested,
            )
            if self._cancel_requested:
                self.after(0, self._on_cancelled)
                return
            if audio is None:
                self.after(0, lambda: messagebox.showerror("Fehler", "Kein Audio erzeugt."))
                self.after(0, self._reset_ui)
                return

            out = settings["output_path"]
            d = os.path.dirname(os.path.abspath(out))
            os.makedirs(d, exist_ok=True)
            sf.write(out, audio, sr)
            elapsed = round(time.time() - t0, 1)
            self.after(0, lambda: self._on_success(elapsed, out))
        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("Generierungsfehler", str(exc)))
            self.after(0, self._reset_ui)

    def _set_progress(self, pct):
        self.after(0, lambda: self.progress_bar.set(pct / 100))

    def _set_status(self, msg):
        self.after(0, lambda: self.status_label.configure(text=msg))

    def _cancel_generation(self):
        self._cancel_requested = True
        self.status_label.configure(text="Wird abgebrochen...")

    def _on_cancelled(self):
        self._reset_ui()
        self.status_label.configure(text="Abgebrochen.")

    def _on_success(self, elapsed, out_path):
        self._reset_ui()
        self.progress_frame.grid_remove()
        self.result_frame.grid()
        self.success_label.configure(text=f"Fertig in {elapsed}s  →  {out_path}")

    def _reset_ui(self):
        self._is_generating = False
        self.generate_btn.configure(state="normal")

    def _open_output_folder(self):
        path = self.settings.get("output_path", DEFAULT_OUTPUT)
        folder = os.path.dirname(os.path.abspath(path))
        if os.path.exists(folder):
            subprocess.Popen(f'explorer "{folder}"')
        else:
            messagebox.showwarning("Ordner nicht gefunden", folder)


if __name__ == "__main__":
    app = App()
    app.mainloop()
