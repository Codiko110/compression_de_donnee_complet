"""Interface graphique Tkinter/ttk.

Toutes les opérations longues tournent dans un thread séparé.  Le thread
graphique ne fait que consommer une file d'événements (``queue.Queue``) via
``after()`` : l'interface ne gèle jamais, y compris pendant les appels ffmpeg.
"""

from __future__ import annotations

import csv
import json
import os
import queue
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from core import audio_codecs, config as C, container, image_codecs, metrics, search
from core.detect import detect
from core.result import CompressionOutcome
from core.utils import CancelledError, ProgressReporter, human_size, tool


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Compresseur multimodal — Texte / Image / Audio / Vidéo")
        self.geometry("1180x790")
        self.minsize(980, 700)

        self.events: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.source_path: str | None = None
        self.outcome: CompressionOutcome | None = None
        self.blob: bytes | None = None
        self.preview_files: list[str] = []
        self.preview_images: list[ImageTk.PhotoImage] = []
        self.busy = False
        self.start_time = 0.0

        self._build_ui()
        self.after(120, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        missing = search.check_environment()
        if missing:
            messagebox.showwarning("Environnement incomplet", "\n\n".join(missing))
        self._log("Prêt. Choisissez un fichier puis « Compresser ».")

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Helvetica", 16, "bold"))
        style.configure("Good.TLabel", foreground="#137333", font=("Helvetica", 11, "bold"))
        style.configure("Bad.TLabel", foreground="#c5221f", font=("Helvetica", 11, "bold"))
        style.configure("Status.TLabel", foreground="#444444")

        top = ttk.Frame(self, padding=12)
        top.pack(fill="x")
        ttk.Label(top, text="Compression multimédia — objectif ≤ 30 %  |  PSNR ≥ 35 dB  |  SSIM ≥ 0,95",
                  style="Title.TLabel").grid(row=0, column=0, columnspan=5, sticky="w", pady=(0, 8))

        ttk.Button(top, text="Choisir un fichier", command=self.choose_file).grid(row=1, column=0)
        self.lbl_file = ttk.Label(top, text="Aucun fichier", width=62, anchor="w")
        self.lbl_file.grid(row=1, column=1, columnspan=3, padx=8, sticky="w")
        ttk.Label(top, text="Mode :").grid(row=1, column=4, padx=(8, 2))
        self.mode = ttk.Combobox(top, values=["Rapide", "Max compression"],
                                 state="readonly", width=16)
        self.mode.current(0)
        self.mode.grid(row=1, column=5)

        ttk.Button(top, text="Compresser", command=self.compress).grid(row=2, column=0, pady=8)
        self.btn_cancel = ttk.Button(top, text="Annuler", command=self.cancel, state="disabled")
        self.btn_cancel.grid(row=2, column=1, pady=8, sticky="w")
        self.lbl_detect = ttk.Label(top, text="Type : —", style="Status.TLabel")
        self.lbl_detect.grid(row=2, column=2, columnspan=4, sticky="w", padx=8)

        prog = ttk.LabelFrame(self, text="Progression", padding=10)
        prog.pack(fill="x", padx=12)
        self.pbar = ttk.Progressbar(prog, mode="determinate", maximum=100)
        self.pbar.pack(fill="x")
        row = ttk.Frame(prog)
        row.pack(fill="x", pady=(6, 0))
        self.lbl_stage = ttk.Label(row, text="En attente", width=64, anchor="w")
        self.lbl_stage.pack(side="left")
        self.lbl_time = ttk.Label(row, text="0,0 s", anchor="e")
        self.lbl_time.pack(side="right")

        # Barre d'actions réservée AVANT le panneau central : sinon le
        # PanedWindow(expand=True) consomme toute la hauteur et les boutons
        # .bin / décompression disparaissent hors de la fenêtre.
        bottom = ttk.LabelFrame(
            self, text="Actions — fichier .bin / décompression / rapport", padding=10)
        bottom.pack(side="bottom", fill="x")

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=12, pady=10)

        left = ttk.Frame(body)
        body.add(left, weight=3)
        right = ttk.Frame(body)
        body.add(right, weight=2)

        metrics_box = ttk.LabelFrame(left, text="Résultat", padding=10)
        metrics_box.pack(fill="x")
        self.lbl_objective = ttk.Label(metrics_box, text="—", style="Status.TLabel")
        self.lbl_objective.grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        self.metrics_vars: dict[str, tk.StringVar] = {}
        for i, key in enumerate(("Taille originale", "Taille compressée", "Ratio", "Gain",
                                  "PSNR", "SSIM", "Codec / paramètres", "Temps")):
            self.metrics_vars[key] = tk.StringVar(value="—")
            ttk.Label(metrics_box, text=key + " :", width=17, anchor="w").grid(
                row=i + 1, column=0, sticky="w")
            ttk.Label(metrics_box, textvariable=self.metrics_vars[key], anchor="w").grid(
                row=i + 1, column=1, columnspan=3, sticky="w")
        self.lbl_psnr = ttk.Label(metrics_box, text="")
        self.lbl_psnr.grid(row=6, column=2, sticky="w")
        self.lbl_ssim = ttk.Label(metrics_box, text="")
        self.lbl_ssim.grid(row=7, column=2, sticky="w")

        table_box = ttk.LabelFrame(left, text="Tous les codecs testés", padding=8)
        table_box.pack(fill="both", expand=True, pady=(10, 0))
        cols = ("codec", "size", "ratio", "psnr", "ssim", "time", "quality", "objective")
        self.table = ttk.Treeview(table_box, columns=cols, show="headings", height=9)
        headings = {"codec": "Codec", "size": "Taille", "ratio": "Ratio", "psnr": "PSNR",
                    "ssim": "SSIM", "time": "Temps", "quality": "Qualité",
                    "objective": "Objectif"}
        widths = {"codec": 230, "size": 90, "ratio": 75, "psnr": 75, "ssim": 75,
                  "time": 70, "quality": 95, "objective": 90}
        for col in cols:
            self.table.heading(col, text=headings[col])
            self.table.column(col, width=widths[col], anchor="w")
        self.table.tag_configure("best", background="#c8e6c9")
        self.table.tag_configure("ok", background="#e8f5e9")
        self.table.tag_configure("bad", background="#ffcdd2")
        self.table.pack(fill="both", expand=True, side="left")
        ttk.Scrollbar(table_box, orient="vertical", command=self.table.yview).pack(
            side="right", fill="y")
        self.table.configure(yscrollcommand=lambda *a: None)

        preview_box = ttk.LabelFrame(right, text="Aperçu avant / après", padding=8)
        preview_box.pack(fill="both", expand=True)
        self.preview_frame = ttk.Frame(preview_box)
        self.preview_frame.pack(fill="both", expand=True)
        self.preview_before = ttk.Label(self.preview_frame, text="Avant\n—", anchor="center")
        self.preview_after = ttk.Label(self.preview_frame, text="Après\n—", anchor="center")
        self.preview_before.pack(side="left", fill="both", expand=True)
        self.preview_after.pack(side="right", fill="both", expand=True)

        log_box = ttk.LabelFrame(right, text="Journal", padding=8)
        log_box.pack(fill="both", expand=True, pady=(10, 0))
        self.log_text = tk.Text(log_box, height=10, wrap="word")
        self.log_text.pack(fill="both", expand=True, side="left")
        ttk.Scrollbar(log_box, orient="vertical", command=self.log_text.yview).pack(
            side="right", fill="y")
        self.log_text.configure(state="disabled")

        # La frame `bottom` a déjà été packée (side="bottom") avant le panneau
        # central ; on ne fait qu'ajouter ses boutons ici.
        ttk.Button(bottom, text="Obtenir le fichier .bin", command=self.export_bin).grid(row=0, column=0)
        ttk.Button(bottom, text="Décompresser un .bin", command=self.decompress_bin).grid(row=0, column=1, padx=8)
        ttk.Button(bottom, text="Exporter le rapport", command=self.export_report).grid(row=0, column=2)
        ttk.Button(bottom, text="Écouter (avant/après)", command=self.play_audio).grid(row=0, column=3, padx=8)
        ttk.Button(bottom, text="Quitter", command=self._on_close).grid(row=0, column=4, padx=8)

    # ------------------------------------------------------------------
    # Journal / file d'événements
    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"• {msg}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _poll(self) -> None:
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            self._handle(event)
        self.after(120, self._poll)

    def _handle(self, event: tuple) -> None:
        kind = event[0]
        if kind == "stage":
            text, frac, elapsed = event[1], event[2], event[3]
            self.lbl_stage.configure(text=str(text))
            if frac is not None:
                self.pbar["value"] = float(frac) * 100
            self._update_time(elapsed, frac)
            self._log(str(text))
        elif kind == "progress":
            self.pbar["value"] = float(event[1]) * 100
        elif kind == "note":
            self._log(str(event[1]))
        elif kind == "outcome":
            self._show_outcome(event[1])
        elif kind == "error":
            messagebox.showerror("Erreur", str(event[1]))
            self._finish_busy()
        elif kind == "preview":
            self._show_preview(event[1])
        elif kind == "finish":
            self._finish_busy()
        elif kind == "decompressed":
            info = event[1]
            self._log(f"Restauré : {info.restored_path} "
                      f"({info.codec}, checksum {'OK' if info.checksum_ok else 'non vérifiable'})")
            messagebox.showinfo("Décompression terminée",
                                f"Fichier restauré :\n{info.restored_path}")
            self._finish_busy()

    def _update_time(self, elapsed: float, frac: float | None) -> None:
        eta = ""
        if frac and frac > 0.05:
            total = elapsed / frac
            eta = f" | restant ≈ {max(0.0, total - elapsed):.1f} s"
        self.lbl_time.configure(text=f"écoulé {elapsed:.1f} s{eta}")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def choose_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Choisir un fichier à compresser",
            filetypes=[("Tous les fichiers", "*.*"),
                       ("Texte", "*.txt *.csv *.json *.xml *.md *.log"),
                       ("Images", "*.png *.jpg *.jpeg *.webp *.avif *.jxl *.bmp"),
                       ("Audio", "*.wav *.mp3 *.flac *.ogg *.opus *.aac *.wma"),
                       ("Vidéo", "*.mp4 *.mkv *.webm *.avi *.mov")])
        if not path:
            return
        self.source_path = path
        self.outcome = None
        self.blob = None
        self.lbl_file.configure(text=path)
        try:
            d = detect(path)
            self.lbl_detect.configure(
                text=f"Type détecté : {C.TYPE_LABELS[d.file_type]} "
                     f"({d.source}, {d.detail}) — {human_size(os.path.getsize(path))}"
                     + (" — déjà compressé" if d.already_compressed else ""))
        except Exception as exc:
            self.lbl_detect.configure(text=f"Détection impossible : {exc}")
        for var in self.metrics_vars.values():
            var.set("—")
        self.lbl_objective.configure(text="—", style="Status.TLabel")
        for row in self.table.get_children():
            self.table.delete(row)
        self.preview_before.configure(image="", text="Avant\n—")
        self.preview_after.configure(image="", text="Après\n—")
        self.preview_images.clear()
        for p in self.preview_files:
            try:
                os.remove(p)
            except OSError:
                pass
        self.preview_files.clear()
        self._log(f"Fichier sélectionné : {path}")

    def compress(self) -> None:
        if not self.source_path:
            messagebox.showinfo("Information", "Choisissez d'abord un fichier.")
            return
        if self.busy:
            return
        self.busy = True
        self.selected_mode = "max" if self.mode.get() == "Max compression" else "fast"
        self.cancel_event.clear()
        self.btn_cancel.configure(state="normal")
        self.pbar["value"] = 0
        self.start_time = time.monotonic()
        for row in self.table.get_children():
            self.table.delete(row)
        worker = threading.Thread(target=self._compress_worker, daemon=True)
        worker.start()

    def _compress_worker(self) -> None:
        reporter = ProgressReporter(emit=self.events.put, cancel=self.cancel_event)
        try:
            outcome = search.compress_file(
                self.source_path, self.selected_mode, reporter)
            self.events.put(("outcome", outcome))
            try:
                preview = self._make_preview(self.source_path, outcome, reporter)
                self.events.put(("preview", preview))
            except Exception as exc:
                self.events.put(("note", f"Aperçu indisponible : {exc}"))
        except CancelledError:
            self.events.put(("note", "Compression annulée."))
        except Exception as exc:
            self.events.put(("error", f"{type(exc).__name__} : {exc}"))
        finally:
            self.events.put(("finish", None))

    def cancel(self) -> None:
        self.cancel_event.set()
        self.lbl_stage.configure(text="Annulation en cours…")
        self._log("Annulation demandée…")

    def export_bin(self) -> None:
        if not self.outcome or not self.outcome.best:
            messagebox.showinfo("Information", "Effectuez d'abord une compression.")
            return
        name = os.path.splitext(os.path.basename(self.source_path))[0] + ".bin"
        path = filedialog.asksaveasfilename(title="Enregistrer le fichier .bin",
                                            defaultextension=".bin", initialfile=name,
                                            filetypes=[("Conteneur binaire", "*.bin")])
        if not path:
            return
        try:
            blob = container.pack_container(self.source_path, self.outcome.best)
            with open(path, "wb") as fh:
                fh.write(blob)
            self.blob = blob
            self._log(f"Conteneur .bin écrit : {path} ({human_size(len(blob))})")
            messagebox.showinfo("Export terminé", f"Fichier .bin enregistré :\n{path}")
        except Exception as exc:
            messagebox.showerror("Erreur d'export", str(exc))

    def decompress_bin(self) -> None:
        bin_path = filedialog.askopenfilename(title="Choisir un .bin",
                                              filetypes=[("Conteneur binaire", "*.bin")])
        if not bin_path:
            return
        if self.busy:
            messagebox.showinfo("Information", "Une opération est déjà en cours.")
            return
        try:
            header = container.read_header(bin_path)
        except Exception as exc:
            messagebox.showerror("Conteneur invalide", str(exc))
            return
        default = header["name"] or ("restored." + header["ext"])
        out_path = filedialog.asksaveasfilename(title="Restaurer sous le nom…",
                                                initialfile=default)
        if not out_path:
            return
        self.busy = True
        self.cancel_event.clear()
        self.btn_cancel.configure(state="normal")
        self.pbar["value"] = 0
        reporter = ProgressReporter(emit=self.events.put, cancel=self.cancel_event)

        def worker() -> None:
            try:
                info = search.decompress_file(bin_path, out_path, reporter)
                self.events.put(("decompressed", info))
            except CancelledError:
                self.events.put(("note", "Décompression annulée."))
            except Exception as exc:
                self.events.put(("error", f"{type(exc).__name__} : {exc}"))
            finally:
                self.events.put(("finish", None))

        threading.Thread(target=worker, daemon=True).start()

    def export_report(self) -> None:
        if not self.outcome:
            messagebox.showinfo("Information", "Effectuez d'abord une compression.")
            return
        path = filedialog.asksaveasfilename(
            title="Exporter le rapport",
            defaultextension=".json",
            initialfile="rapport_compression.json",
            filetypes=[("JSON", "*.json"), ("CSV", "*.csv")])
        if not path:
            return
        try:
            report = self.outcome.report()
            if path.lower().endswith(".csv"):
                with open(path, "w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(["codec", "id", "taille", "ratio", "psnr", "ssim",
                                     "temps", "qualite_ok", "objectif", "parametres", "note"])
                    for r in report["candidates"]:
                        writer.writerow([r["codec"], r["codec_id"], r["size"], r["ratio"],
                                         r["psnr"], r["ssim"], r["elapsed"],
                                         r["passes_quality"], r["objective_met"],
                                         json.dumps(r["params"], ensure_ascii=False), r["note"]])
            else:
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(report, fh, ensure_ascii=False, indent=2)
            self._log(f"Rapport exporté : {path}")
        except Exception as exc:
            messagebox.showerror("Erreur d'export", str(exc))

    def play_audio(self) -> None:
        if not tool("ffplay") or not self.source_path:
            messagebox.showinfo("Information", "ffplay est requis pour l'aperçu audio.")
            return
        import subprocess
        try:
            subprocess.Popen(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
                              self.source_path])
        except Exception as exc:
            messagebox.showerror("Lecture", str(exc))

    # ------------------------------------------------------------------
    # Affichage des résultats
    # ------------------------------------------------------------------
    def _finish_busy(self) -> None:
        self.busy = False
        self.cancel_event.clear()
        self.btn_cancel.configure(state="disabled")

    def _show_outcome(self, outcome: CompressionOutcome) -> None:
        self.outcome = outcome
        self.pbar["value"] = 100
        best = outcome.best
        self.metrics_vars["Taille originale"].set(human_size(outcome.original_size))
        if best is None:
            self.lbl_objective.configure(text="NON ATTEINT — aucun résultat", style="Bad.TLabel")
            return
        self.metrics_vars["Taille compressée"].set(human_size(best.size))
        self.metrics_vars["Ratio"].set(f"{best.ratio * 100:.1f} %")
        self.metrics_vars["Gain"].set(f"×{1 / max(best.ratio, 1e-9):.1f} "
                                      f"({(1 - best.ratio) * 100:.1f} % économisés)")
        self.metrics_vars["PSNR"].set("—" if best.psnr is None else f"{best.psnr:.2f} dB")
        self.metrics_vars["SSIM"].set("—" if best.ssim is None else f"{best.ssim:.4f}")
        self.metrics_vars["Codec / paramètres"].set(
            f"{best.name} — {json.dumps(best.params, ensure_ascii=False)}")
        self.metrics_vars["Temps"].set(f"{outcome.elapsed:.1f} s "
                                       f"(codec {best.elapsed:.1f} s)")

        if outcome.objective_met:
            self.lbl_objective.configure(text="OBJECTIF ATTEINT ✔", style="Good.TLabel")
        else:
            self.lbl_objective.configure(text="NON ATTEINT ✘", style="Bad.TLabel")
        psnr_ok = best.lossless or (best.psnr is not None and best.psnr >= C.MIN_PSNR)
        ssim_ok = best.lossless or (best.ssim is not None and best.ssim >= C.MIN_SSIM)
        self.lbl_psnr.configure(text="✓" if psnr_ok else "✘",
                                foreground="#137333" if psnr_ok else "#c5221f")
        self.lbl_ssim.configure(text="✓" if ssim_ok else "✘",
                                foreground="#137333" if ssim_ok else "#c5221f")
        if outcome.reason:
            self._log("Conclusion : " + outcome.reason)

        for res in sorted(outcome.results, key=lambda r: (r.ratio, -(r.ssim or 0))):
            tag = "best" if res is best else ("ok" if res.objective_met else "bad")
            self.table.insert("", "end", tags=(tag,), values=(
                res.name, human_size(res.size), f"{res.ratio * 100:.1f} %",
                "—" if res.psnr is None else f"{res.psnr:.2f}",
                "—" if res.ssim is None else f"{res.ssim:.4f}",
                f"{res.elapsed:.1f} s",
                "OK" if res.passes else "insuffisant",
                "ATTEINT" if res.objective_met else "non"))

    # ------------------------------------------------------------------
    # Aperçu
    # ------------------------------------------------------------------
    def _tmp(self, suffix: str) -> str:
        fd, path = tempfile.mkstemp(prefix="mcm_preview_", suffix=suffix)
        os.close(fd)
        self.preview_files.append(path)
        return path

    def _make_preview(self, path: str, outcome: CompressionOutcome,
                      reporter: ProgressReporter) -> dict[str, Any]:
        best = outcome.best
        if best is None:
            return {"kind": "none"}
        ftype = outcome.file_type
        if ftype == C.TEXT:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return {"kind": "text", "before": fh.read(4000), "after": fh.read(4000)}
        if ftype == C.IMAGE:
            before = Image.fromarray(metrics.load_image_rgb(path))
            enc = self._tmp(".img")
            with open(enc, "wb") as fh:
                fh.write(best.payload)
            dec = self._tmp(".png")
            image_codecs.decode_payload(best.payload, dec, best.params, reporter)
            after = Image.fromarray(metrics.load_image_rgb(dec))
            return {"kind": "image", "before": before, "after": after}
        if ftype == C.AUDIO:
            before = self._waveform_image(path, reporter)
            enc = self._tmp(".aud")
            with open(enc, "wb") as fh:
                fh.write(best.payload)
            params = dict(best.params)
            params.setdefault("ext", enc.rsplit(".", 1)[-1])
            dec = self._tmp(".wav")
            audio_codecs.decode_payload(best.payload, dec, params, reporter)
            after = self._waveform_image(dec, reporter)
            return {"kind": "image", "before": before, "after": after}
        if ftype == C.VIDEO:
            png1 = self._tmp(".png")
            metrics.extract_video_frame(path, png1, 1.0, reporter)
            enc = self._tmp(".vid")
            with open(enc, "wb") as fh:
                fh.write(best.payload)
            png2 = self._tmp(".png")
            # Le payload auto-descriptif est dans .bin ; ici on reconstruit une
            # vidéo décodable à partir des paramètres du meilleur candidat.
            from core import video_codecs
            dec = self._tmp(".mkv")
            video_codecs.decode_payload(best.payload, dec, best.params, reporter)
            metrics.extract_video_frame(dec, png2, 1.0, reporter)
            return {"kind": "image",
                    "before": Image.open(png1).convert("RGB"),
                    "after": Image.open(png2).convert("RGB")}
        return {"kind": "none"}

    def _waveform_image(self, audio_path: str,
                        reporter: ProgressReporter) -> Image.Image:
        data = metrics.decode_audio_raw(audio_path, reporter=reporter)
        mono = data.mean(axis=1)
        width, height = 360, 220
        n = len(mono)
        buckets = np.array_split(np.abs(mono), width)
        env = np.array([float(b.max()) if len(b) else 0.0 for b in buckets])
        img = Image.new("RGB", (width, height), "#0d1b2a")
        draw = ImageDraw.Draw(img)
        mid = height // 2
        draw.line([(0, mid), (width, mid)], fill="#415a77", width=1)
        for x, v in enumerate(env):
            h = int(min(1.0, v) * (mid - 6))
            draw.line([(x, mid - h), (x, mid + h)], fill="#4cc9f0")
        return img

    def _show_preview(self, data: dict[str, Any]) -> None:
        if data.get("kind") == "text":
            for label, text in ((self.preview_before, "AVANT :\n" + data["before"]),
                                (self.preview_after, "APRÈS (décodé) :\n" + data["after"])):
                label.configure(image="", text=text[:1500], justify="left", anchor="nw")
            return
        if data.get("kind") != "image":
            return
        for label, img in ((self.preview_before, data["before"]),
                           (self.preview_after, data["after"])):
            thumb = img.copy()
            thumb.thumbnail((360, 300))
            photo = ImageTk.PhotoImage(thumb)
            self.preview_images.append(photo)
            label.configure(image=photo, text="")

    def _on_close(self) -> None:
        self.cancel_event.set()
        for p in self.preview_files:
            try:
                os.remove(p)
            except OSError:
                pass
        self.destroy()


def main() -> None:
    App().mainloop()
