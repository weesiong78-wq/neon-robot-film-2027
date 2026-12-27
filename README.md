# 新年机器人短片 2027 · Neon Robot Film 2027

一部 60 秒的 3D 动画短片：跨年夜，橙色机器人和蓝色好朋友在霓虹屋顶上赛跑，慢动作飞跃、滑铲、拉着灯串绳救人、一起飞，最后午夜倒数、烟花和 “Happy New Year 2027”。

整部片都是代码：机器人、城市、繁体中文招牌、骨架、动作、镜头和音效，全部由 Claude Opus 5.6 写成 Python，经 Blender 的 Python 接口（bpy，不开界面）自动建模、做动画、渲染，在 Mac mini（M5 Pro，Metal GPU）上完成。

- 片子和制作流程：https://www.koopa.ai/calendar/2026-12-26-new-year-robot-film-in-code/
- 60 秒 · 24 fps · 1440 帧 · 27 个镜头，排在 120 BPM 节拍网格上
- 48 采样每帧约 6 秒：横屏版约 2.5 小时，竖屏 9:16 版（每个镜头单独机位）约 3 小时

by PoseWise.Koopa.AI

## 注意

这是为这一部片写的代码，里面有大量关键帧数字，不是通用工具。适合用来看思路、参考做法。

仓库里**只有代码**，没有放：
- 配乐（来自 Suno，按账号授权，不能再分发）：请换成你自己的音乐，放在 `music/`，再按自己的节拍改 `tools/edit_60s.py`
- 片尾标题字图（用 Gemini 画的）：`title/A1.png`、`title/V1.png` 请自己准备
- 字体、贴图、渲染输出和缓存

## 环境

- Python 3.13，`pip install -r requirements.txt`（bpy 5.3.1 直接从 PyPI 安装，不需要另外装 Blender 应用）
- macOS + Apple silicon，Cycles 用 Metal GPU（其他平台需改 `src3/render.py` 里的设备设置）
- 字体放在 `fonts/`（都是 SIL OFL 开源字体）：
  - Zen Maru Gothic（Black、Bold）https://fonts.google.com/specimen/Zen+Maru+Gothic
  - Dela Gothic One https://fonts.google.com/specimen/Dela+Gothic+One
  - Noto Sans TC https://fonts.google.com/noto/specimen/Noto+Sans+TC
  - Noto Serif TC https://fonts.google.com/noto/specimen/Noto+Serif+TC
  - LXGW WenKai TC（Bold）https://github.com/lxgw/LxgwWenkaiTC
  - WDXL Lubrifont TC https://fonts.google.com/specimen/WDXL+Lubrifont+TC
  - Yusei Magic https://fonts.google.com/specimen/Yusei+Magic
  - Monoton https://fonts.google.com/specimen/Monoton
  - Orbitron https://fonts.google.com/specimen/Orbitron
- 人群倒数的声音（可选）：Kokoro TTS 模型 `kokoro-v1.0.int8.onnx` 和 `voices-v1.0.bin` 放在 `dl_tts/`（https://github.com/thewh1teagle/kokoro-onnx/releases）

## 怎么跑

```sh
python tools/make_signs.py          # 霓虹招牌贴图
python tools/fireworks_sfx.py       # 烟花音效（程序合成，没有采样）
python tools/edit_60s.py            # 把音乐剪成 60 秒（先换成你的音乐）
python src3/drive.py setup          # 机器人零件、贴图、每个镜头的物理
python src3/drive.py final 48       # 正式渲染（exr/）+ 后期调色（png/）
python src3/drive.py clip           # 每个镜头输出 H.264 片段（clips/）
python src3/audio.py                # 按镜头表生成音效和混音
python src3/deliver.py youtube      # 合成成片（另有 wide | tiktok | story）
```

在命令前加 `VERT=1` 就是竖屏 1080×1920 版本（用 exr_v、png_v、clips_v 文件夹）。`drive.py status` 看进度，每一步都可以停下再继续。

主要文件：`film.py`（27 个镜头和节拍网格）、`robot_bl.py` / `robot_parts.py` / `rig.py`（机器人和骨架）、`city.py` / `tex_signs.py`（城市和招牌）、`act.py` / `anim.py`（动作）、`rope.py`（灯串绳）、`fireworks.py`、`post.py`（辉光和调色）、`audio.py` / `snd_lib.py`（音效）、`vert_shots.py`（竖屏机位）。

---

## English

A 60-second 3D animated New Year short: two robots race across neon rooftops, a slow-motion jump, a slide, a rescue on a lamp rope, a flight together, then the midnight countdown, fireworks and "Happy New Year 2027".

Everything is code. Claude Opus 5.6 wrote Python that drives Blender through its Python API (bpy, headless) to build the robots, city, Traditional Chinese signs, rig, animation, cameras and sound effects; it was rendered on a Mac mini (M5 Pro, Metal GPU). Film and workflow: https://www.koopa.ai/calendar/2026-12-26-new-year-robot-film-in-code/

This code was written for this one film (lots of keyframe numbers), so read it for the approach rather than as a tool. **Code only**: the music (Suno, licensed to the account), the end-title lettering (drawn with Gemini), fonts, textures and renders are not included. Bring your own music into `music/` and adjust `tools/edit_60s.py`; fonts and the optional Kokoro TTS model are listed above. Setup: Python 3.13 and `pip install -r requirements.txt`; run order is in **怎么跑** above, and `VERT=1` makes the 9:16 version.

MIT License · by PoseWise.Koopa.AI
