# 安装小歪卡点 · Install xwkadian

复制这一句给能使用本地文件和命令行的 AI Agent。

```text
请从 https://github.com/yinxiaowai/xwkadian 安装小歪卡点 Skill，按 INSTALL.md 配置依赖并运行自检，完成后告诉我怎么调用。
```

## 给执行安装的 Agent

1. 只安装 [skills/xwkadian](skills/xwkadian) 这个完整目录。识别当前宿主的个人技能位置，已有同名目录先比较并保护用户改动。不要只复制 SKILL.md，也不要安装整个仓库或获取演示分支。可用原生安装器指向 `https://github.com/yinxiaowai/xwkadian/tree/main/skills/xwkadian`。也可以下载[正式安装包](https://github.com/yinxiaowai/xwkadian/releases/latest/download/xwkadian.zip)，把顶层 xwkadian 放进宿主技能目录。确认层级是 xwkadian/SKILL.md。
2. 使用 Python 3.10+。优先复用可用的隔离环境。缺少依赖时，在技能目录外创建专用虚拟环境，用该环境的解释器执行以下命令。先将当前目录切换到实际安装的 xwkadian 目录。系统路径需要 FFmpeg、ffprobe 与 libx264。按本机平台的包管理方式补齐，缺少权限就报告原因。
3. 运行基础自检。请记住解释器及技能路径，在用户的工作目录执行后续剪辑。只报告真实安装位置、自检结果和当前宿主调用方式。不能安装或执行代码的环境请说明限制。无需扫描相册或导入歌曲来验证安装。

```sh
python -m pip install -r requirements.txt
python -X utf8 -B scripts/doctor.py
python -X utf8 -B scripts/selftest.py
```

基础自检只确认运行环境和测试样例。制作时先读[逐图分割、修正与验收流程](skills/xwkadian/references/edges.md#逐层验收记录)。使用 object 或 hybrid 时，在实际剪辑环境安装 onnxruntime 并用 `python -B scripts/segment.py --install` 校验或下载约 183 MB 的 SAM 2 权重。先用本批素材试分割，再逐层复查。手写字稿模式需要 Playwright 与 Chromium，普通中文排字和片尾已带思源宋体。仅安装时不要默认下载模型或浏览器。

## 其他入口

支持 [Skills CLI](https://github.com/vercel-labs/skills) 的环境也可先用下列命令选择对应 Agent，再执行上面的环境检查。

```sh
npx skills add yinxiaowai/xwkadian --skill xwkadian -g
```

[Codex](https://developers.openai.com/codex/skills/) 可直接发送以下一句。

```text
$skill-installer 请安装 https://github.com/yinxiaowai/xwkadian/tree/main/skills/xwkadian ，安装后配置依赖并运行 scripts/doctor.py 和 scripts/selftest.py。
```

安装后在 Codex 用 `$xwkadian`，支持斜杠技能的宿主可用 `/xwkadian`。若未发现新技能，请开启新会话或重启宿主。

## English

Install the entire [skills/xwkadian](skills/xwkadian) folder into your agent's skill directory. You can use its native GitHub installer, the [release ZIP](https://github.com/yinxiaowai/xwkadian/releases/latest/download/xwkadian.zip), or the CLI above. Use Python 3.10+ in a virtual environment with FFmpeg, ffprobe and libx264 on PATH. Run the setup and checks above from the installed directory. For object or hybrid segmentation, install onnxruntime and run `python -B scripts/segment.py --install` in that environment. Test on a real crop and inspect every layer before rendering. Bring your own soundtrack and photos or clips. The demos and recording are separate from the install. A host that cannot run local commands cannot render the MP4.
