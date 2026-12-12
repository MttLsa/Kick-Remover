"""TMFU Kick Remover - TMFU audiovibe."""
import os
import sys
import json
import subprocess
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import tkinter.font as tkfont

# ffmpeg incluso nell'app: lo mettiamo in testa al PATH prima di usare il motore
_base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
for _d in (_base, os.path.join(_base, 'bin')):
    if os.path.isfile(os.path.join(_d, 'ffmpeg')):
        os.environ['PATH'] = _d + os.pathsep + os.environ.get('PATH', '')
        break
os.environ['PATH'] += os.pathsep + '/opt/homebrew/bin' + os.pathsep + '/usr/local/bin'

import kick_engine as ke  # noqa: E402

APP_NAME = 'TMFU Kick Remover'
CFG = os.path.expanduser('~/Library/Application Support/TMFU Kick Remover/config.json')
LOG = os.path.expanduser('~/Library/Logs/TMFU Kick Remover.log')


def log(msg):
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, 'a') as f:
            f.write(msg + '\n')
    except OSError:
        pass
FILETYPES = [('Audio', '*.wav *.wave *.aif *.aiff *.flac *.mp3 *.WAV *.AIF *.AIFF *.FLAC *.MP3'),
             ('Tutti i file', '*.*')]


class App:
    def __init__(self, root):
        self.root = root
        self.path = None
        self.outdir = self._load_outdir()
        root.title(APP_NAME)
        root.resizable(False, False)
        fam = 'Inter' if 'Inter' in tkfont.families() else tkfont.nametofont('TkDefaultFont').actual('family')
        self.f = (fam, 13)
        style = ttk.Style()
        for s in ('TLabel', 'TButton', 'TScale', 'TCheckbutton'):
            style.configure(s, font=self.f)

        frm = ttk.Frame(root, padding=20)
        frm.grid()
        ttk.Label(frm, text=APP_NAME, font=(fam, 18, 'bold')).grid(columnspan=3, sticky='w')
        ttk.Label(frm, text='by TMFU audiovibe', font=(fam, 11)).grid(columnspan=3, sticky='w', pady=(0, 12))

        self.btn_open = ttk.Button(frm, text='Apri brano', command=self.open_file)
        self.btn_open.grid(row=2, column=0, sticky='w')
        self.lbl_file = ttk.Label(frm, text='Nessun brano selezionato', width=42)
        self.lbl_file.grid(row=2, column=1, columnspan=2, sticky='w', padx=10)

        self.btn_dir = ttk.Button(frm, text='Imposta cartella', command=self.set_folder)
        self.btn_dir.grid(row=3, column=0, sticky='w', pady=(8, 0))
        self.lbl_dir = ttk.Label(frm, width=42)
        self.lbl_dir.grid(row=3, column=1, columnspan=2, sticky='w', padx=10, pady=(8, 0))
        self._show_outdir()

        self.sens = tk.DoubleVar(value=1.0)
        self.click = tk.DoubleVar(value=1.0)
        self.cleanup = tk.DoubleVar(value=0.0)
        self._slider(frm, 4, 'Sensibilità', self.sens, 0.5, 2.0)
        self._slider(frm, 5, 'Rimozione click', self.click, 0.0, 1.0)
        self._slider(frm, 6, 'Pulizia extra', self.cleanup, 0.0, 1.0)

        self.snare = tk.BooleanVar(value=False)
        self.chk_snare = ttk.Checkbutton(frm, text='Rimuovi anche lo snare', variable=self.snare)
        self.chk_snare.grid(row=7, column=0, columnspan=3, sticky='w', pady=(10, 0))

        self.btn_run = ttk.Button(frm, text='Elabora ed esporta', command=self.start, state='disabled')
        self.btn_run.grid(row=8, column=0, columnspan=3, pady=(16, 8), sticky='we')
        self.bar = ttk.Progressbar(frm, mode='indeterminate')
        self.bar.grid(row=9, column=0, columnspan=3, sticky='we')
        self.status = ttk.Label(frm, text='')
        self.status.grid(row=10, column=0, columnspan=3, sticky='w', pady=(6, 0))

    def _slider(self, frm, row, text, var, lo, hi):
        ttk.Label(frm, text=text).grid(row=row, column=0, sticky='w', pady=6)
        ttk.Scale(frm, from_=lo, to=hi, variable=var, length=260).grid(row=row, column=1, padx=10)
        val = ttk.Label(frm, width=5)
        val.grid(row=row, column=2, sticky='e')
        upd = lambda *_: val.config(text=f'{var.get():.2f}')
        var.trace_add('write', upd)
        upd()

    def _load_outdir(self):
        try:
            d = json.load(open(CFG)).get('outdir')
            return d if d and os.path.isdir(d) else None
        except (OSError, ValueError):
            return None

    def _show_outdir(self):
        self.lbl_dir.config(text=('Esporta in: ' + os.path.basename(self.outdir.rstrip('/')) + '/')
                            if self.outdir else 'Esporta in: accanto al file originale')

    def set_folder(self):
        d = filedialog.askdirectory(title='Scegli la cartella di esportazione', mustexist=True,
                                    initialdir=self.outdir or os.path.expanduser('~/Music'))
        if not d:
            return
        if not os.access(d, os.W_OK):
            messagebox.showerror(APP_NAME, f'Non posso scrivere in questa cartella:\n{d}')
            return
        self.outdir = d
        self._show_outdir()
        try:
            os.makedirs(os.path.dirname(CFG), exist_ok=True)
            json.dump({'outdir': d}, open(CFG, 'w'))
        except OSError:
            pass

    def open_file(self):
        p = filedialog.askopenfilename(title='Apri brano', filetypes=FILETYPES)
        if p:
            self.path = p
            self.lbl_file.config(text=os.path.basename(p))
            self.btn_run.config(state='normal')
            self.status.config(text='')

    def start(self):
        if not self.path:
            return
        self.btn_run.config(state='disabled')
        self.btn_open.config(state='disabled')
        self.btn_dir.config(state='disabled')
        self.chk_snare.config(state='disabled')
        self.status.config(text='Elaborazione in corso…')
        self.bar.start(12)
        args = (self.path, self.sens.get(), self.cleanup.get(), self.click.get(), self.outdir, self.snare.get())
        threading.Thread(target=self.work, args=args, daemon=True).start()

    def work(self, path, sens, cleanup, click, outdir=None, snare=False):
        try:
            log(f'--- {path}\nPATH={os.environ.get("PATH")}')
            x, sr = ke.load_audio(path)
            rest, kick, onsets, _ = ke.process(x, sr, sens=sens, cleanup=cleanup, click=click, verbose=False)
            base = os.path.splitext(path)[0]
            if outdir:
                base = os.path.join(outdir, os.path.basename(base))
            outs = [base + ' - senza kick.wav', base + ' - solo kick.wav']
            datas = [rest, kick]
            n_snare = None
            if snare:
                try:
                    rest2, sn, s_on = ke.process_snare(rest, sr, sens=sens, amount=click, verbose=False)
                    n_snare = len(s_on)
                    outs = [base + ' - senza kick e snare.wav', base + ' - solo kick.wav',
                            base + ' - solo snare.wav']
                    datas = [rest2, kick, sn]
                except RuntimeError as e:  # nessuno snare: esportiamo comunque il kick
                    log(f'snare: {e}')
                    n_snare = 0
            for out, data in zip(outs, datas):
                ke.save_wav(out, data, sr, 24)
                if not os.path.isfile(out) or os.path.getsize(out) == 0:
                    raise IOError(f'Il file non è stato scritto:\n{out}')
                log(f'salvato: {out}')
            self.root.after(0, self.done, None, (len(onsets), n_snare), outs)
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc()
            log(tb)
            if isinstance(e, subprocess.CalledProcessError):
                msg = (f'ffmpeg non è riuscito a leggere o scrivere il file (codice {e.returncode}).\n'
                       'Se il brano è su Scrivania/Documenti/Download, consenti l\'accesso in '
                       'Impostazioni di Sistema > Privacy e sicurezza > File e cartelle.')
            else:
                msg = f'{type(e).__name__}: {e}'
            self.root.after(0, self.done, f'{msg}\n\nDettagli nel log:\n{LOG}', (0, None), None)

    def done(self, err, n, folder):
        self.bar.stop()
        self.btn_run.config(state='normal')
        self.btn_open.config(state='normal')
        self.btn_dir.config(state='normal')
        self.chk_snare.config(state='normal')
        n, n_snare = n
        if err:
            self.status.config(text='Errore.')
            messagebox.showerror(APP_NAME, f"Si è verificato un errore:\n\n{err}")
        else:
            outs = folder
            found = f'Kick trovati: {n}'
            if n_snare == 0:
                found += ' (nessuno snare riconoscibile: rimosso solo il kick)'
            elif n_snare:
                found += f', snare trovati: {n_snare}'
            self.status.config(text=f'Fatto: {found}.')
            names = '\n'.join(os.path.basename(o) for o in outs)
            messagebox.showinfo(APP_NAME, f'Fatto! {found}\n\nFile salvati in:\n'
                                          f'{os.path.dirname(outs[0])}\n\n{names}')
            subprocess.run(['open', '-R', outs[0]], check=False)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
