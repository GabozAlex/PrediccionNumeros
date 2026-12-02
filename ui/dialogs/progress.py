import tkinter as tk
from tkinter import scrolledtext
import io
import contextlib
import threading
import traceback
from ui.style import apply_scrolledtext_style, center_window


class ProgressDialog:
    def __init__(self, parent, title, task_func, args=(), on_done=None):
        self.parent = parent
        self.dialog = tk.Toplevel(parent)
        self.dialog.title(title)
        self.dialog.geometry("500x300")
        self.dialog.transient(parent)
        center_window(self.dialog, parent, minsize=(420, 240))

        txt = scrolledtext.ScrolledText(self.dialog, wrap="word")
        apply_scrolledtext_style(txt)
        txt.pack(fill="both", expand=True, padx=10, pady=10)

        def safe_insert(text):
            self.dialog.after(0, lambda: txt.insert("end", text))

        def wrapper():
            try:
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    if args:
                        task_func(*args)
                    else:
                        task_func()
                safe_insert(output.getvalue())
            except Exception as e:
                safe_insert(f"ERROR: {e}\n")
                safe_insert(traceback.format_exc())
            finally:
                safe_insert("\nProceso completado.\nPuede cerrar esta ventana.")
                if on_done is not None:
                    self.dialog.after(0, on_done)

        t = threading.Thread(target=wrapper, daemon=True)
        t.start()