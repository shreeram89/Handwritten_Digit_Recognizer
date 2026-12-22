# Handwritten Digit Recognizer (Browser-Only · GitHub Pages)

Draw a digit (`0–9`) on the canvas and get instant predictions from your PyTorch **`MNISTCNN`** model—running.

## Files

| File | Purpose |
| :--- | :--- |
| `index.html` | Main web page & layout |
| `style.css` | Responsive dark-mode UI |
| `app.js` | Drawing canvas, MNIST center-of-mass preprocessing & ONNX inference |
| `model.onnx` | Actual CNN Model |
| `.nojekyll` | Ensures GitHub Pages serves static files directly |

---


---

## Features
- Smooth mouse, trackpad, stylus & touch drawing (white on black)
- Auto-crop, aspect-preserving 20×20 resize, and center-of-mass centering into 28×28
- Live 28×28 input preview showing exactly what the CNN sees
- Live prediction toggle, adjustable brush size, **Undo**, **Clear**, and keyboard shortcuts (`Enter` predict, `C`/`Esc` clear, `Ctrl+Z` undo)
- Fallback **Load .onnx file** button if `model.onnx` hasn't been added yet
