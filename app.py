import customtkinter as ctk
from tkinter import filedialog, messagebox
import threading
import json
import os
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
    "pause_mode": "Gleiche Pause überall",
    "ref_audio": DEFAULT_REF_AUDIO,
    "output_path": DEFAULT_OUTPUT,
    "last_text": "",
    "manual_split": False,
}

_model = None


def get_model():
    global _model
    if _model is None:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        _model = ChatterboxMultilingualTTS.from_pretrained()
    return _model


def split_text(text, manual_mode):
    if manual_mode:
        chunks = [c.strip() for c in text.split("---") if c.strip()]
    else:
        chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    return chunks


def count_sections(text, manual_mode):
    return len(split_text(text, manual_mode))


def get_silence(sr, duration):
    return np.zeros(int(sr * duration), dtype=np.float32)


def generate_audio(text, settings, progress_cb, status_cb, cancel_flag):
    manual_mode = settings.get("manual_split", False)
    chunks = split_text(text, manual_mode)
    if not chunks:
        return None, 0

    model = get_model()
    ref_audio = settings["ref_audio"]
    pause_mode = settings["pause_mode"]
    kurze = settings["kurze_pause"]
    lange = settings["lange_pause"]

    all_audio = []
    sr = None
    total = len(chunks)

    raw_chunks = text.split("---") if manual_mode else text.split("\n\n")
    has_blank_after = []
    for i, raw in enumerate(raw_chunks):
        if i + 1 < len(raw_chunks):
            has_blank_after.append(raw_chunks[i + 1].strip() == "")
        else:
            has_blank_after.append(False)

    chunk_blank_flags = []
    raw_idx = 0
    for chunk in chunks:
        while raw_idx < len(raw_chunks) and raw_chunks[raw_idx].strip() != chunk:
            raw_idx += 1
        if raw_idx < len(raw_chunks):
            chunk_blank_flags.append(has_blank_after[raw_idx])
            raw_idx += 1
        else:
            chunk_blank_flags.append(False)

    for i, chunk in enumerate(chunks):
        if cancel_flag():
            return None, 0

        preview = chunk[:60] + "..." if len(chunk) > 60 else chunk
        status_cb(f"Abschnitt {i + 1} von {total}: {preview}")
        progress_cb(int((i / total) * 100))

        wav = model.generate(
            chunk,
            audio_prompt_path=ref_audio,
            exaggeration=settings["exaggeration"],
            cfg_weight=settings["cfg_weight"],
            temperature=settings["temperature"],
        )

        if hasattr(wav, "numpy"):
            audio_np = wav.numpy().squeeze()
        elif isinstance(wav, np.ndarray):
            audio_np = wav.squeeze()
        else:
            audio_np = np.array(wav).squeeze()

        if sr is None:
            sr = 24000

        all_audio.append(audio_np)

        if i < total - 1:
            if pause_mode == "Gleiche Pause überall":
                pause_dur = kurze
            elif pause_mode == "Lange Pause nach leerem Absatz":
                pause_dur = lange if chunk_blank_flags[i] else kurze
            else:
                pause_dur = lange if chunk.rstrip().endswith((".", "!", "?")) else kurze

            all_audio.append(get_silence(sr, pause_dur))

    final_audio = np.concatenate(all_audio)
    return final_audio, sr


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Herr Pfoten TTS Studio")
        self.geometry("900x700")
        self.resizable(False, False)

        self.settings = self._load_settings()
        self._cancel_requested = False
        self._is_generating = False

        self._build_ui()
        self._apply_settings()
        self._update_section_count()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_settings(self):
        if os.path.exists(SETTINGS_PATH):
            try:
                with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                settings = dict(DEFAULT_SETTINGS)
                settings.update(loaded)
                return settings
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

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=6)
        self.grid_columnconfigure(1, weight=4)
        self.grid_rowconfigure(0, weight=1)

        self._build_left()
        self._build_right()

    def _build_left(self):
        left = ctk.CTkFrame(self, corner_radius=0)
        left.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(left, text="Skript", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=10, pady=(10, 2)
        )

        self.text_input = ctk.CTkTextbox(
            left,
            font=ctk.CTkFont(family="Courier New", size=12),
            wrap="word",
        )
        self.text_input.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 4))
        self.text_input.bind("<KeyRelease>", self._on_text_change)

        meta_frame = ctk.CTkFrame(left, fg_color="transparent")
        meta_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 4))
        meta_frame.grid_columnconfigure(1, weight=1)

        self.section_label = ctk.CTkLabel(meta_frame, text="0 Abschnitte erkannt")
        self.section_label.grid(row=0, column=0, sticky="w")

        self.manual_var = ctk.BooleanVar(value=self.settings.get("manual_split", False))
        manual_cb = ctk.CTkCheckBox(
            meta_frame,
            text='Manuelle Aufteilung mit "---"',
            variable=self.manual_var,
            command=self._on_setting_change,
        )
        manual_cb.grid(row=0, column=1, sticky="e")

        self.generate_btn = ctk.CTkButton(
            left,
            text="Generieren",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=44,
            command=self._start_generation,
        )
        self.generate_btn.grid(row=3, column=0, sticky="ew", padx=10, pady=(4, 4))

        self.progress_frame = ctk.CTkFrame(left, fg_color="transparent")
        self.progress_frame.grid(row=4, column=0, sticky="ew", padx=10, pady=(0, 4))
        self.progress_frame.grid_columnconfigure(0, weight=1)
        self.progress_frame.grid_remove()

        self.progress_bar = ctk.CTkProgressBar(self.progress_frame)
        self.progress_bar.set(0)
        self.progress_bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))

        self.status_label = ctk.CTkLabel(
            self.progress_frame, text="", wraplength=480, justify="left"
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

        self.result_frame = ctk.CTkFrame(left, fg_color="transparent")
        self.result_frame.grid(row=5, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.result_frame.grid_columnconfigure(0, weight=1)
        self.result_frame.grid_remove()

        self.success_label = ctk.CTkLabel(
            self.result_frame, text="", text_color="#2ecc71"
        )
        self.success_label.grid(row=0, column=0, sticky="w")

        self.open_folder_btn = ctk.CTkButton(
            self.result_frame,
            text="Datei öffnen",
            command=self._open_output_folder,
        )
        self.open_folder_btn.grid(row=1, column=0, sticky="ew", pady=(4, 0))

    def _build_right(self):
        right = ctk.CTkScrollableFrame(self, corner_radius=0)
        right.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=10)
        right.grid_columnconfigure(0, weight=1)

        def section(parent, text, row):
            ctk.CTkLabel(
                parent, text=text, font=ctk.CTkFont(size=13, weight="bold")
            ).grid(row=row, column=0, sticky="w", pady=(14, 4))

        def slider_row(parent, row, label, key, from_, to, step, default):
            frame = ctk.CTkFrame(parent, fg_color="transparent")
            frame.grid(row=row, column=0, sticky="ew", pady=2)
            frame.grid_columnconfigure(1, weight=1)

            val_var = ctk.StringVar(value=f"{self.settings.get(key, default):.2f}")
            ctk.CTkLabel(frame, text=label, width=160, anchor="w").grid(
                row=0, column=0, sticky="w"
            )
            val_label = ctk.CTkLabel(frame, textvariable=val_var, width=40)
            val_label.grid(row=0, column=2, sticky="e", padx=(4, 0))

            steps = round((to - from_) / step)
            slider = ctk.CTkSlider(
                frame,
                from_=from_,
                to=to,
                number_of_steps=steps,
                command=lambda v, k=key, var=val_var: self._on_slider(k, v, var),
            )
            slider.set(self.settings.get(key, default))
            slider.grid(row=0, column=1, sticky="ew", padx=(4, 4))
            return slider

        r = 0
        section(right, "Audio Einstellungen", r); r += 1

        self.slider_exaggeration = slider_row(right, r, "Ausdrucksstärke", "exaggeration", 0.25, 2.0, 0.05, 0.75); r += 1
        self.slider_cfg = slider_row(right, r, "Sprechtempo", "cfg_weight", 0.0, 1.0, 0.05, 0.2); r += 1
        self.slider_temp = slider_row(right, r, "Natürlichkeit", "temperature", 0.5, 1.5, 0.05, 0.8); r += 1
        self.slider_kurz = slider_row(right, r, "Kurze Pause (s)", "kurze_pause", 0.1, 1.5, 0.1, 0.4); r += 1
        self.slider_lang = slider_row(right, r, "Lange Pause (s)", "lange_pause", 0.3, 2.0, 0.1, 0.8); r += 1

        ctk.CTkLabel(right, text="Pausen-Modus", anchor="w").grid(
            row=r, column=0, sticky="w", pady=(8, 2)
        ); r += 1

        self.pause_mode_var = ctk.StringVar(value=self.settings.get("pause_mode", "Gleiche Pause überall"))
        self.pause_dropdown = ctk.CTkOptionMenu(
            right,
            variable=self.pause_mode_var,
            values=[
                "Gleiche Pause überall",
                "Lange Pause nach leerem Absatz",
                "Automatisch nach Satzzeichen",
            ],
            command=lambda v: self._on_setting_change(),
        )
        self.pause_dropdown.grid(row=r, column=0, sticky="ew", pady=(0, 4)); r += 1

        section(right, "Referenz-Stimme", r); r += 1

        self.ref_var = ctk.StringVar(value=self.settings.get("ref_audio", DEFAULT_REF_AUDIO))
        ref_entry = ctk.CTkEntry(right, textvariable=self.ref_var)
        ref_entry.grid(row=r, column=0, sticky="ew"); r += 1
        ref_entry.bind("<FocusOut>", lambda e: self._on_path_change("ref_audio", self.ref_var))

        ctk.CTkButton(right, text="Durchsuchen", command=self._browse_ref).grid(
            row=r, column=0, sticky="ew", pady=(2, 4)
        ); r += 1

        section(right, "Ausgabe", r); r += 1

        self.out_var = ctk.StringVar(value=self.settings.get("output_path", DEFAULT_OUTPUT))
        out_entry = ctk.CTkEntry(right, textvariable=self.out_var)
        out_entry.grid(row=r, column=0, sticky="ew"); r += 1
        out_entry.bind("<FocusOut>", lambda e: self._on_path_change("output_path", self.out_var))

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

    def _apply_settings(self):
        last_text = self.settings.get("last_text", "")
        if last_text:
            self.text_input.insert("1.0", last_text)

    def _on_text_change(self, event=None):
        self._update_section_count()
        self.settings["last_text"] = self.text_input.get("1.0", "end-1c")

    def _update_section_count(self):
        text = self.text_input.get("1.0", "end-1c")
        manual = self.manual_var.get()
        n = count_sections(text, manual)
        self.section_label.configure(text=f"{n} Abschnitte erkannt")

    def _on_slider(self, key, value, val_var):
        self.settings[key] = round(float(value), 3)
        val_var.set(f"{float(value):.2f}")
        self._save_settings()

    def _on_setting_change(self):
        self.settings["manual_split"] = self.manual_var.get()
        self.settings["pause_mode"] = self.pause_mode_var.get()
        self._update_section_count()
        self._save_settings()

    def _on_path_change(self, key, var):
        self.settings[key] = var.get()
        self._save_settings()

    def _browse_ref(self):
        path = filedialog.askopenfilename(
            title="Referenz-Audio wählen",
            filetypes=[("Audio Dateien", "*.wav *.mp3"), ("Alle Dateien", "*.*")],
        )
        if path:
            self.ref_var.set(path)
            self.settings["ref_audio"] = path
            self._save_settings()

    def _browse_output(self):
        path = filedialog.asksaveasfilename(
            title="Ausgabepfad wählen",
            defaultextension=".wav",
            filetypes=[("WAV Dateien", "*.wav")],
        )
        if path:
            self.out_var.set(path)
            self.settings["output_path"] = path
            self._save_settings()

    def _reset_settings(self):
        self.settings = dict(DEFAULT_SETTINGS)
        self.manual_var.set(False)
        self.pause_mode_var.set("Gleiche Pause überall")
        self.ref_var.set(DEFAULT_REF_AUDIO)
        self.out_var.set(DEFAULT_OUTPUT)
        self.slider_exaggeration.set(0.75)
        self.slider_cfg.set(0.2)
        self.slider_temp.set(0.8)
        self.slider_kurz.set(0.4)
        self.slider_lang.set(0.8)
        self._save_settings()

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
        self.progress_frame.grid()
        self.result_frame.grid_remove()
        self.progress_bar.set(0)
        self.status_label.configure(text="Modell wird geladen...")

        current_settings = dict(self.settings)
        current_settings["manual_split"] = self.manual_var.get()
        current_settings["pause_mode"] = self.pause_mode_var.get()
        current_settings["ref_audio"] = self.ref_var.get()
        current_settings["output_path"] = self.out_var.get()

        t = threading.Thread(
            target=self._generation_worker,
            args=(text, current_settings),
            daemon=True,
        )
        t.start()

    def _generation_worker(self, text, settings):
        start = time.time()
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
            if audio is None or sr is None:
                self.after(0, lambda: messagebox.showerror("Fehler", "Kein Audio erzeugt."))
                self.after(0, self._reset_ui)
                return

            out_path = settings["output_path"]
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            sf.write(out_path, audio, sr)
            elapsed = round(time.time() - start, 1)
            self.after(0, lambda: self._on_success(elapsed))
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Fehler bei der Generierung", str(e)))
            self.after(0, self._reset_ui)

    def _set_progress(self, value):
        self.after(0, lambda: self.progress_bar.set(value / 100))

    def _set_status(self, text):
        self.after(0, lambda: self.status_label.configure(text=text))

    def _cancel_generation(self):
        self._cancel_requested = True
        self.status_label.configure(text="Wird abgebrochen...")

    def _on_cancelled(self):
        self._reset_ui()
        self.status_label.configure(text="Abgebrochen.")

    def _on_success(self, elapsed):
        self._reset_ui()
        self.progress_frame.grid_remove()
        self.result_frame.grid()
        self.success_label.configure(
            text=f"Fertig in {elapsed}s  →  {self.settings['output_path']}"
        )

    def _reset_ui(self):
        self._is_generating = False
        self.generate_btn.configure(state="normal")

    def _open_output_folder(self):
        path = self.settings.get("output_path", DEFAULT_OUTPUT)
        folder = os.path.dirname(path)
        if os.path.exists(folder):
            subprocess.Popen(f'explorer "{folder}"')
        else:
            messagebox.showwarning("Ordner nicht gefunden", folder)


if __name__ == "__main__":
    app = App()
    app.mainloop()
