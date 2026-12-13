---
title: FlexMark
emoji: 💧
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Adaptive, robust image watermarking (MMSys 2024)
---

# FlexMark demo

Interactive demo and REST API for **FlexMark: Adaptive Watermarking Method for Images**
(M. A. Arab, A. Ghorbanpour, M. Hefeeda, ACM MMSys 2024).

- UI: embed a short message, apply a distortion (JPEG, blur, noise, …), and extract it back.
- API: `POST /api/embed`, `POST /api/extract`, `GET /api/health` — interactive docs at `/docs`.

Code: https://github.com/maarab-sfu/FlexMark
