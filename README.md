# 小歪卡点 · Cedar Shed 创意卡点视频

[English](README_EN.md) · [文旅风光](https://yinxiaowai.github.io/xwkadian/#shanhe) · [旅行相册](https://yinxiaowai.github.io/xwkadian/#travel) · [一句话安装](INSTALL.md) · [下载 v1.0.1](https://github.com/yinxiaowai/xwkadian/releases/latest/download/xwkadian.zip)

## 作者介绍

作者：AI尹小歪

中国美术学院AI中心特聘讲师  
WaytoAGI 认证讲师 & 视频学社主理人 & AI工具测评专家  
资深AIGC实战创作者、企业AI培训讲师

赛博吉他歌手

🔯为你挖掘各种AI效率工具  
📘保姆级教程带你拆解AI工具热门玩法

欢迎关注我的两个内容入口：公众号看完整图文拆解，视频号看工具实测与案例演示。

<table>
  <tr>
    <td align="center" valign="top" width="50%">
      <strong>微信公众号｜小歪的AI工具箱</strong><br>
      AI 资讯、保姆级教程与完整图文拆解<br><br>
      <a href="assets/images/wechat-qr.png"><img src="assets/images/wechat-qr.png" width="314" alt="小歪的AI工具箱公众号二维码"></a>
    </td>
    <td align="center" valign="top" width="50%">
      <strong>视频号｜AI尹小歪</strong><br>
      AI 工具实测、案例演示与视频教程<br><br>
      <a href="assets/images/wechat-channels-qr.jpg"><img src="assets/images/wechat-channels-qr.jpg" width="220" alt="AI尹小歪视频号二维码"></a>
    </td>
  </tr>
</table>

我的个人专栏：https://waytoagi.feishu.cn/wiki/Pddywh6NqiRKb4kaJBscAbf9nUA

## [▶ 文旅风光｜山河中国](https://yinxiaowai.github.io/xwkadian/#shanhe)

[![点击播放《山河中国》](assets/images/shanhe.jpg)](https://yinxiaowai.github.io/xwkadian/#shanhe)

**[▶ 播放《山河中国》](https://yinxiaowai.github.io/xwkadian/#shanhe)**　8 个景点 · 15.2 秒

这一条我用了 8 张风景照。点开听第三镜的天门洞，第一下是石阶和石碑，下一拍换成左侧山坡。等右侧山坡和洞口依次亮过，整幅画面才恢复彩色。

## [▶ 旅行相册｜我的 2026 旅行记忆](https://yinxiaowai.github.io/xwkadian/#travel)

[![点击播放《我的 2026 旅行记忆》](assets/images/travel.jpg)](https://yinxiaowai.github.io/xwkadian/#travel)

**[▶ 播放《我的 2026 旅行记忆》](https://yinxiaowai.github.io/xwkadian/#travel)**　10 张旅行照片 · 15.2 秒

同一段音乐，我又用 10 张旅行照片剪了一条。开头，玻璃桥上的背影和倒影先亮，两侧的白色栏杆跟着敲击声轮流亮起来。再看第三张，手里的英语课本先亮，下一拍，封面上的彩色山丘就出现在眼前。

## 复制这一句给你的 AI Agent

```text
请从 https://github.com/yinxiaowai/xwkadian 安装小歪卡点 Skill，按 INSTALL.md 配置依赖并运行自检，完成后告诉我怎么调用。
```

适合能看图、读写本地文件并运行 Python 和 FFmpeg 的 Agent。没有执行环境的聊天工具无法直接导出 MP4。[安装说明与命令行入口](INSTALL.md) · [单独下载 ZIP](https://github.com/yinxiaowai/xwkadian/releases/latest/download/xwkadian.zip)

## 安装后怎么用

**上传一份你有权使用的音乐，再上传照片或视频。** 也可以指明哪个视频的声音用来卡点。演示视频带声音，安装包不含演示视频和音乐。只有画面时，Agent 会提示你补一份音源。

支持斜杠指令的 Agent 可以这样说，Codex 用 `$xwkadian`。

```text
/xwkadian 用我上传的音乐和这批旅行照片、视频做一条年度回忆。先听音乐，告诉我最多能放几镜，再帮我选片。镜内不加字，片尾写「我的 2026」。
```

```text
$xwkadian 用我指定的活动视频里的音乐，配合另外这组照片做校园短片。竖版 9:16，先拟好每一镜的小标题给我确认。
```

| 你给的配乐 | Agent 怎么剪 |
| --- | --- |
| 匹配 Cedar Shed 的约 14.2 秒片段 | 核验 59 个拍点，沿用原节奏和三串连续快拍。复杂场景建议 7～8 镜，最多 12 镜，照片和视频片段合计。 |
| 其他音乐、不同起点或不同剪法 | 分析起音、重音、停顿、连击和尾音。先核定镜头上限，再逐份选片。时长相同也要重新核对节奏。 |

一张照片或一段视频算一镜。几十份素材都可以作为候选。Agent 会比较横竖裁图，挑开头和结尾，处理重复内容，沿主体边缘分区，跟踪运动画面。整片统一采用 16:9、9:16 或 3:4。可选小题字、印章和一秒片尾，署名由你决定。

交付包括 MP4、逐帧审片页、选片和顺序记录、卡点表。剪辑脚本依赖完整的 [Skill 目录](skills/xwkadian)，只读一份 Markdown 无法运行渲染。核心脚本在本地处理文件。选择 AI 宿主或外部工具时，请留意其数据处理方式。

## 演示与音乐说明

《山河中国》和《我的 2026 旅行记忆》由 AI 尹小歪制作，示例配乐为 Koloto 的 [Cedar Shed](https://koloto.bandcamp.com/track/cedar-shed)，用于展示剪辑效果。音乐相关权利归相应权利人，安装本工具不包含音乐使用许可。请按自己的发布场景选择可用音源。若对展示内容有权利方面的疑问，可通过 [Issues](https://github.com/yinxiaowai/xwkadian/issues) 提供作品名称和相关页面，我会核实并处理。请勿公开上传个人证件或私人相册。
