# Attribution

The SM90 modules are modified versions of Ant Group's [cuLA](https://github.com/inclusionAI/cuLA/tree/main/cula/ops/kda/sm90) KDA implementation. Copyright 2025–2026 Ant Group Co., Ltd. See LICENSE-Apache-2.0.txt. The K1 and K2 sources also acknowledge [FlashKDA](https://github.com/MoonshotAI/FlashKDA) under MIT. Upstream file headers are retained.

This dense inference variant uses BF16 matrix operands and FP32 state accumulation. It computes affine maps in parallel, propagates the state with a compensated product and reads out the segments independently. The RelayKDA contributions are licensed under the Apache License, Version 2.0. See LICENSE-Apache-2.0.txt for the full license. The original FlashKDA portions retain the MIT notice and terms below.

## MIT License

Copyright (c) 2026 MoonshotAI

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
