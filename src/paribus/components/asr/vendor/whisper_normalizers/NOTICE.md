# Whisper text normalizers

Copied from https://github.com/openai/whisper (`whisper/normalizers/`), commit
`86098128c0b4f24f0e2aa2994de830614b474227` (2027-01-02), MIT License, Copyright (c) 2022 OpenAI.

    Permission is hereby granted, free of charge, to any person obtaining a copy of this
    software and associated documentation files (the "Software"), to deal in the Software
    without restriction, including without limitation the rights to use, copy, modify, merge,
    publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
    to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or
    substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
    INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
    PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
    FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

Files: `basic.py`, `english.py`, `english.json`, unchanged except:

- `basic.py`: the `regex` import and the `split_letters` option are removed (paribus does not
  use letter splitting, and it would add a dependency).
- `english.py`: the spelling map is read with `with open(..., encoding="utf-8")`. The original
  leaves the file open (a `ResourceWarning`, which fails the suite) and uses the platform's
  default encoding, which is not UTF-8 on Windows. It needs `more-itertools`, a direct dependency.
