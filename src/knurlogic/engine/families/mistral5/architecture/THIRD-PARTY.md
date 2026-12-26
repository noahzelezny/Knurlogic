# Third-party source vendored here

Every module in this folder is a copy of a model implementation from
another project, taken deliberately and recorded in `PROVENANCE.md`. They
are loaded into `sys.modules` by `knurlogic.engine.register`; nothing is
written into anyone's `site-packages`.

## Licenses

| file | upstream project | license |
|---|---|---|
| `mistral5/` (its tower, `vision.py`, from upstream's pixtral) | mlx-vlm at 07500b6f9e | MIT — Copyright (c) 2025 Prince Canuma |
| the sums in `mistral5/quantized_rows.py` | mlx 0.32.3, `kernels/quantized.h` | MIT — Copyright © 2023 Apple Inc. |

Some files carry no copyright header upstream; they are covered by their
project's MIT license regardless, and are listed here so the obligation is
discharged in one place.

## MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Staying current is the point

Vendoring pins a KNOWN version; it is not a reason to hold an old one.
Re-vendor when upstream moves, and let the smoke decide whether the new one is
better.

## Replacing these

The plan is to own these implementations rather than carry copies. A file
replaced by an independent implementation should be removed from the table
above in the same commit that replaces it — leaving a stale attribution is
its own kind of wrong.
