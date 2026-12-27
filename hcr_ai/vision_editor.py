"""Standalone desktop ROI editor for hybrid HCR2 screen detectors."""
from __future__ import annotations
import json, queue, threading, time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from .android import ADBBridge

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "vision_regions.json"
TEMPLATE_DIR = ROOT / "vision_templates"

class RegionStore:
    def __init__(self):
        self.path = CONFIG_PATH
        self.data = {"version": 1, "regions": []}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self.data.setdefault("regions", [])
    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
    def add(self, region):
        self.data["regions"].append(region); self.save()
    def remove(self, index):
        del self.data["regions"][index]; self.save()

class HybridRegionDetector:
    def __init__(self, tesseract_cmd=None, embedding_model=None):
        self.tesseract_cmd, self.embedding_model = tesseract_cmd, embedding_model
        self._embedding_encoder = None
    def _embedding(self, crop):
        from .embeddinggemma import EmbeddingGemmaImageEncoder
        if self._embedding_encoder is None:
            self._embedding_encoder = EmbeddingGemmaImageEncoder(
                self.embedding_model or "models/embeddinggemma-2"
            )
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return self._embedding_encoder.encode_image(rgb)
    def score(self, crop, region):
        mode = region.get("detector", "image")
        if mode == "image":
            path = region.get("template")
            if path and not Path(path).is_absolute(): path = ROOT / path
            if not path or not Path(path).is_file():
                raise RuntimeError("Save a reference crop first.")
            template = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if template is None: raise RuntimeError("Cannot read reference template.")
            if crop.shape[:2] != template.shape[:2]:
                crop = cv2.resize(crop, (template.shape[1], template.shape[0]))
            return float(np.clip(cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)[0, 0], 0, 1))
        if mode == "embedding":
            if "embedding" not in region: raise RuntimeError("Save an EmbeddingGemma 2 reference first.")
            current = self._embedding(crop)
            ref = np.asarray(region["embedding"], dtype=np.float32).reshape(-1)
            if ref.shape != current.shape or not np.isfinite(ref).all():
                raise RuntimeError("Saved embedding is invalid or was created by another model.")
            ref /= max(float(np.linalg.norm(ref)), 1e-12)
            return float(np.clip(np.dot(current, ref), -1.0, 1.0))
        if mode == "ocr":
            try: import pytesseract
            except ImportError as exc: raise RuntimeError("Install pytesseract.") from exc
            if self.tesseract_cmd: pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            text = pytesseract.image_to_string(gray, lang=region.get("language", "eng"),
                                                config="--psm 7").strip()
            expected = " ".join(region.get("expected_text", "").casefold().split())
            actual = " ".join(text.casefold().split())
            return (1.0 if expected and expected in actual else 0.0), text
        raise ValueError(f"Unknown detector: {mode}")
    def capture_reference(self, crop, region):
        mode = region.get("detector", "image")
        if mode == "image":
            TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
            path = TEMPLATE_DIR / f"{region['id']}.png"
            if not cv2.imwrite(str(path), crop): raise RuntimeError("Could not save template.")
            region["template"] = str(path.relative_to(ROOT))
        elif mode == "embedding":
            region["embedding"] = self._embedding(crop).tolist()
            region["embedding_model"] = "google/embeddinggemma-2"
            region["embedding_dimensions"] = 768
        else:
            raise RuntimeError("OCR uses expected_text; it does not need an image reference.")

class VisualDetectorEditor:
    def __init__(self, config=None):
        config = config or {}
        self.adb = ADBBridge(config.get("adb_serial"), config.get("adb_timeout_sec", 5))
        self.store = RegionStore()
        self.detector = HybridRegionDetector(config.get("tesseract_cmd"), config.get("embedding_model"))
        self.frame = self.tk_image = None
        self.q = queue.Queue(maxsize=1); self.stop_event = threading.Event()
        self.drag_start = self.drag_rect = None; self.selected = None
        self.root = tk.Tk()
        self.root.title("HCR-Temporal AI — Visual Detector Editor")
        self.root.geometry("1180x820")
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.worker = threading.Thread(target=self._capture, daemon=True); self.worker.start()
        self.root.after(100, self._refresh)
    def _build(self):
        outer = ttk.Frame(self.root, padding=8); outer.pack(fill="both", expand=True)
        left = ttk.Frame(outer); left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(outer, width=310); right.pack(side="right", fill="y", padx=(10,0))
        self.canvas = tk.Canvas(left, bg="#17191d", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._begin); self.canvas.bind("<B1-Motion>", self._move)
        self.canvas.bind("<ButtonRelease-1>", self._end)
        self.status = tk.StringVar(value="Connecting to Android device…")
        ttk.Label(left, textvariable=self.status).pack(fill="x", pady=6)
        ttk.Label(right, text="Observation regions", font=("Segoe UI",12,"bold")).pack(anchor="w")
        self.listbox = tk.Listbox(right, height=12, exportselection=False); self.listbox.pack(fill="x", pady=6)
        self.listbox.bind("<<ListboxSelect>>", self._select)
        self.name = tk.StringVar(value="start_button"); self.kind = tk.StringVar(value="image")
        self.threshold = tk.DoubleVar(value=0.88); self.expected = tk.StringVar(); self.language = tk.StringVar(value="eng")
        ttk.Label(right,text="Name").pack(anchor="w"); ttk.Entry(right,textvariable=self.name).pack(fill="x",pady=(0,6))
        ttk.Label(right,text="Detector").pack(anchor="w")
        ttk.Combobox(right,textvariable=self.kind,state="readonly",values=("image","embedding","ocr")).pack(fill="x",pady=(0,6))
        ttk.Label(right,text="Similarity threshold (0–1)").pack(anchor="w")
        ttk.Scale(right,from_=0.5,to=1.0,variable=self.threshold,orient="horizontal").pack(fill="x")
        ttk.Label(right,textvariable=self.threshold).pack(anchor="e")
        ttk.Label(right,text="Expected OCR text").pack(anchor="w")
        ttk.Entry(right,textvariable=self.expected).pack(fill="x",pady=(0,6))
        ttk.Label(right,text="OCR language").pack(anchor="w")
        ttk.Combobox(right,textvariable=self.language,state="readonly",values=("eng","rus","rus+eng")).pack(fill="x",pady=(0,8))
        for label, fn in [
            ("Draw region with mouse", self._arm),
            ("Save reference for selected region", self._save_reference),
            ("Test selected detector", self._test),
            ("Delete selected region", self._delete),
            ("Save configuration", self._save),
        ]: ttk.Button(right,text=label,command=fn).pack(fill="x",pady=3)
        ttk.Separator(right).pack(fill="x",pady=8)
        self.result = tk.StringVar(value="Waiting for live frame")
        ttk.Label(right,textvariable=self.result,wraplength=285).pack(anchor="w")
        ttk.Label(right,text="Draw a tight rectangle over the live phone image. Regions use normalized coordinates and survive preview resizing. Image/Embedding need a reference; OCR reads only this crop.",wraplength=285,justify="left").pack(anchor="w",pady=10)
        self._reload()
    def _capture(self):
        while not self.stop_event.is_set():
            try:
                frame = self.adb.screenshot()
                try: self.q.put_nowait(frame)
                except queue.Full:
                    try: self.q.get_nowait()
                    except queue.Empty: pass
                    self.q.put_nowait(frame)
            except Exception as exc:
                try: self.q.put_nowait(("error",str(exc)))
                except queue.Full: pass
            self.stop_event.wait(0.35)
    def _refresh(self):
        try:
            item=self.q.get_nowait()
            if isinstance(item,tuple): self.status.set("ADB: "+item[1])
            else:
                self.frame=item; self._draw()
                h,w=item.shape[:2]; self.status.set(f"Phone frame: {w}×{h} | ADB preview")
        except queue.Empty: pass
        if not self.stop_event.is_set(): self.root.after(60,self._refresh)
    def _draw(self):
        if self.frame is None:return
        cw,ch=max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height())
        h,w=self.frame.shape[:2]; scale=min(cw/w,ch/h); dw,dh=int(w*scale),int(h*scale)
        ox,oy=(cw-dw)//2,(ch-dh)//2; self.view=(scale,ox,oy,dw,dh)
        rgb=cv2.cvtColor(self.frame,cv2.COLOR_BGR2RGB)
        self.tk_image=ImageTk.PhotoImage(Image.fromarray(rgb).resize((dw,dh),Image.Resampling.BILINEAR))
        self.canvas.delete("all"); self.canvas.create_image(ox,oy,anchor="nw",image=self.tk_image)
        for i,r in enumerate(self.store.data["regions"]):
            x1=ox+int(r["x"]*w*scale); y1=oy+int(r["y"]*h*scale)
            x2=ox+int((r["x"]+r["w"])*w*scale); y2=oy+int((r["y"]+r["h"])*h*scale)
            color="#35d07f" if i==self.selected else "#4b9de8"
            self.canvas.create_rectangle(x1,y1,x2,y2,outline=color,width=2)
            self.canvas.create_text(x1+4,y1+4,anchor="nw",text=r["name"],fill=color)
        if self.drag_rect:self.canvas.create_rectangle(*self.drag_rect,outline="#ffcc55",width=2,dash=(4,2))
    def _arm(self): self.result.set("Drag a rectangle over the phone image.")
    def _begin(self,e):
        if self.frame is not None:self.drag_start=(e.x,e.y);self.drag_rect=(e.x,e.y,e.x,e.y)
    def _move(self,e):
        if self.drag_start:self.drag_rect=(*self.drag_start,e.x,e.y);self._draw()
    def _end(self,e):
        if not self.drag_start or self.frame is None:return
        x0,y0=self.drag_start;self.drag_start=None
        scale,ox,oy,dw,dh=self.view
        ax,bx=sorted((x0,e.x));ay,by=sorted((y0,e.y))
        ax,ay=max(ox,ax),max(oy,ay);bx,by=min(ox+dw,bx),min(oy+dh,by)
        if bx-ax<4 or by-ay<4:self.drag_rect=None;self._draw();return
        h,w=self.frame.shape[:2]
        r={"id":f"region_{int(time.time()*1000)}","name":self.name.get().strip() or "region",
           "detector":self.kind.get(),"threshold":float(self.threshold.get()),
           "x":round((ax-ox)/scale/w,6),"y":round((ay-oy)/scale/h,6),
           "w":round((bx-ax)/scale/w,6),"h":round((by-ay)/scale/h,6),
           "expected_text":self.expected.get().strip(),"language":self.language.get()}
        self.store.add(r);self.selected=len(self.store.data["regions"])-1
        self.drag_rect=None;self._reload();self._draw();self.result.set("Created "+r["name"])
    def _reload(self):
        self.listbox.delete(0,"end")
        for r in self.store.data["regions"]:self.listbox.insert("end",f"{r['name']} [{r['detector']}]")
        if self.selected is not None and self.selected<self.listbox.size():self.listbox.selection_set(self.selected)
    def _select(self,_=None):
        sel=self.listbox.curselection()
        if not sel:return
        self.selected=sel[0];r=self.store.data["regions"][self.selected]
        self.name.set(r["name"]);self.kind.set(r["detector"]);self.threshold.set(r.get("threshold",0.88))
        self.expected.set(r.get("expected_text",""));self.language.set(r.get("language","eng"));self._draw()
    def _crop(self):
        if self.frame is None or self.selected is None:raise RuntimeError("Select a region and wait for a frame.")
        r=self.store.data["regions"][self.selected];h,w=self.frame.shape[:2]
        x1,y1=int(r["x"]*w),int(r["y"]*h)
        x2=max(x1+1,int((r["x"]+r["w"])*w));y2=max(y1+1,int((r["y"]+r["h"])*h))
        return self.frame[y1:y2,x1:x2].copy(),r
    def _sync_selected(self, r):
        r.update(name=self.name.get().strip() or r["name"], detector=self.kind.get(),
                 threshold=float(self.threshold.get()), expected_text=self.expected.get().strip(),
                 language=self.language.get())
    def _save_reference(self):
        try:
            crop,r=self._crop();self._sync_selected(r);self.detector.capture_reference(crop,r);self.store.save()
            self.result.set("Reference saved: "+r["name"])
        except Exception as exc:messagebox.showerror("Reference error",str(exc))
    def _test(self):
        try:
            crop,r=self._crop();self._sync_selected(r)
            score=self.detector.score(crop,r)
            if isinstance(score,tuple):self.result.set(f"OCR text: {score[1]!r}; expected-text match: {score[0]:.0%}")
            else:
                threshold=float(self.threshold.get())
                self.result.set(f"Similarity: {score:.3f}; threshold: {threshold:.2f}; "+("PASS" if score>=threshold else "below threshold"))
        except Exception as exc:messagebox.showerror("Detector error",str(exc))
    def _delete(self):
        if self.selected is None:return
        self.store.remove(self.selected);self.selected=None;self._reload();self._draw()
    def _save(self):
        if self.selected is not None:
            r=self.store.data["regions"][self.selected];self._sync_selected(r)
        self.store.save();self._reload();self._draw();self.result.set("Saved "+str(self.store.path))
    def close(self):
        self.stop_event.set();self.root.destroy()
    def run(self):self.root.mainloop()

def launch_vision_editor(config):
    VisualDetectorEditor(config).run()
