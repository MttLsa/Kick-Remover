# TMFU Kick Remover

App per macOS (Intel, da macOS 12 in su) di **TMFU audiovibe** che rimuove solo il kick da un brano intero.
Esporta `<nome> - senza kick.wav` e `<nome> - solo kick.wav` (24 bit) accanto al file originale, oppure nella cartella scelta con **Imposta cartella** (la scelta viene ricordata).
Spuntando **Rimuovi anche lo snare** l'app toglie anche il rullante ed esporta `<nome> - senza kick e snare.wav`, `<nome> - solo kick.wav` e `<nome> - solo snare.wav` (se nel brano non c'è uno snare riconoscibile viene rimosso solo il kick).
Formati supportati: WAV, AIFF, FLAC, MP3 (ffmpeg è già incluso).

## Scaricare
1. Vai su **Releases** (colonna a destra della pagina GitHub) e apri l'ultima release.
2. Scarica `TMFU-Kick-Remover-macOS-Intel.zip`, decomprimilo e sposta `TMFU Kick Remover.app` in **Applicazioni**.

## Prima apertura
L'app non è firmata da Apple, quindi la prima volta macOS la blocca. Due modi:
- **Clic destro** sull'app → **Apri** → **Apri** (su Sequoia, se non basta: Impostazioni di Sistema → Privacy e sicurezza → "Apri comunque").
- Oppure da Terminale:
  ```bash
  xattr -cr "/Applications/TMFU Kick Remover.app"
  ```
