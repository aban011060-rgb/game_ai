# 装甲交锋 · 双人坦克智能对战

在随机迷宫里进行一对一人机对战，或观看两种 AI 策略交手。炮弹会反弹，也可能击中发射者。三个本地对手可以离线使用，无需 API 密钥。

## Windows 免安装版

[下载 Windows x64 免安装版（35.8 MiB）](https://github.com/aban011060-rgb/game_ai/releases/download/v1.0.0/ArmorDuel-Windows-x64.zip) · [查看版本说明](https://github.com/aban011060-rgb/game_ai/releases/tag/v1.0.0)

Windows 10 / 11 用户请完整解压，保留同级的 `data` 文件夹，双击 **启动游戏.exe** 即可离线游玩。无需另装 Python、Conda 或 CUDA。免安装版使用全场视野。想训练模型或切换视野，可按下方步骤运行开发版。

## 从源码运行开发版

开发环境使用 Python 3.11。在虚拟环境中安装运行、训练和评测所需的主要依赖，再从项目根目录启动。

```bash
python -m pip install pygame numpy requests torch gymnasium pettingzoo stable-baselines3 pandas matplotlib
python main.py
```

Windows 也可双击「启动游戏.cmd」。脚本优先查找项目所在盘的 `conda_envs\game_ai` 环境，找不到时调用 PATH 中的 Python。完整开发环境版本见 [requirements.txt](requirements.txt)，其中 PyTorch 使用 CUDA 12.8 构建，其他环境请选用适合本机的 PyTorch 版本。

| 场景 | 操作 |
|---|---|
| 菜单 | 上下选择设置行，左右切换模式、阵营和对手，Enter 开始 |
| 人机 | WASD 移动，鼠标瞄准，左键开火，装填间隔 0.8 秒 |
| 观战 | V 切换 AI 视野，G 切换 DQN 辅助，空格切换播放速度 |
| 战绩与回放 | 菜单 Tab 查看本次战绩，结算后 R 回放、Enter 重赛 |
| 暂停与地图 | Esc 暂停或继续，暂停时 M 返回菜单，N 换图 |

## 模型与代码

- [game](game) 实现迷宫、碰撞、弹道、界面和回放。[agents](agents) 实现控制器和辅助决策。
- [models](models) 包含 GRU 环绕游击、V6 近战突击、DQN s23 机动射手，以及训练对照和测试依赖的权重。默认观战为 GRU 对 V6。
- [envs](envs) 提供 Gymnasium 和 PettingZoo 接口。[training](training) 提供训练、换边对战和评测工具。
- [notebooks](notebooks) 提供实验步骤。06、07 的历史复核需要本地原始实验数据。仓库不包含训练日志、个人回放或课程交付包。

## 可选的大模型驾驶

在菜单按 L 设置兼容 Chat Completions 的服务地址、模型 ID 和密钥。只使用可信服务。开局后程序会向该服务发送战场状态，可能产生费用。每辆车每局最多请求 18 次。回放不发请求。

Windows 将配置保存在 `%LOCALAPPDATA%\TankDuel\models.json`，密钥由当前用户的 DPAPI 加密。请勿分享配置文件、含凭据的截图或原始日志。回放可能包含模型 ID 和决策说明。测试使用模拟服务与虚构凭据。

## 测试

```bash
python -m unittest discover -s tests -v
```

缺少原始正式评测记录时，依赖该批回放的测试会跳过。运行游戏后，完整对局保存在 `results/replays`，中断对局保存在 `results/aborted`。可用 `python main.py --replay <文件路径>` 打开指定回放。
