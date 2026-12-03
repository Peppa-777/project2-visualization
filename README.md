# Project 2：用 Matplotlib 画分类器在 Iris 上的结果

一句话：在 Iris 的花瓣长、花瓣宽这两个特征上，比较两个分类器怎么划分三朵花，再把二分类模型的分界面和概率画成 3D 图，最后加一个训练过程回放。

课程 starter 已经把数据、切分、模型和出图流程写好了，我补的是 `tasks.py` 里四个画图函数，外加自己写的 `extension.py`。

Task 4 只要从几个扩展里选一个做，我选的是「训练过程回放」，别的选项没做。

## 我改了什么

`tasks.py`（四个必做函数 + 一个扩展用的）

| 函数 | 画什么 |
| --- | --- |
| `plot_regions` | 三块预测区域（淡橙/淡蓝/淡绿）+ 深色边界线 + 150 朵花的散点 |
| `plot_probabilities` | 三个类各一张概率图，统一 0–1 色标，白线是 0.5 |
| `plot_boundary_3d` | 3D 散点 + 灰色平面 `P(virginica) = 0.5`，平面方程由模型系数解出 `x₄` |
| `plot_probability_3d` | 11×11×7 的探针格，每个格子用 viridis 上色表示 P(virginica) |
| `draw_frame` | 给扩展用：拿某一步的权重和偏置，重画那一轮的分类区域 |

`extension.py`（自己加的扩展）

读 `data/learning_states.npz`（301 组权重、偏置）和 `data/learning_history.csv`（每一轮的准确率），把训练过程画成一帧一帧的动画，再挑 6 轮拼成一张静态图放进报告。点开 `outputs/extension_replay.gif` 能看到分类边界是怎么从很歪的位置慢慢转到最后的样子的。

## 仓库里有什么

```
project2-visualization/
├── main.py            课程给的流程，我没改
├── tasks.py           我补的四个函数（外加 draw_frame）
├── extension.py       扩展：回放训练过程
├── requirements.txt   依赖
├── data/              learning_history.csv + learning_states.npz
├── outputs/           跑出来的图（7 张 png + 1 个 gif）
└── task-sources/      课程 Task-1..4 的 pdf
```

## 怎么跑

```bash
python -m pip install -r requirements.txt
python main.py --completed
python extension.py
```

`--completed` 的意思是：四个函数只要还有一个没实现，脚本就直接报错退出，防止“图没画出来但脚本显示成功”。

## 结果

- 逻辑回归验证集准确率 **0.9111**（45 朵错 4 朵）
- 随机森林验证集准确率 **0.9556**（45 朵错 2 朵）
- 3D 二分类模型（100 朵非 setosa，直接用厘米）在训练数据上准确率 0.97

两张分类区域图对比可以看到：setosa 和另外两类之间基本是一条直线就能分开，难的是 versicolor 和 virginica 交界的地方。两个模型错的是同一批花，比如花瓣长 5.0、宽 1.7 那朵，两种模型都判成了 virginica。

## 几张图怎么看

- `logistic_regions.png` / `forest_regions.png`：颜色是预测的类别，点是真实的花。边界附近点压线是正常的。
- `logistic_probabilities.png` / `forest_probabilities.png`：三张图横纵坐标一样，只有颜色深浅不同，白色那条是 0.5 等值线。随机森林的色块是方块状的，因为它由 100 棵树的叶子投票平均出来，不是光滑函数。
- `boundary_3d.png`：x₂ 是花萼宽，x₃ 花瓣长，x₄ 花瓣宽，单位都是厘米。灰平面就是模型认为“五五开”的位置。
- `probability_3d.png`：小方块是探针（我自己造的点，不是数据），颜色越黄表示越像 virginica。
- `extension_replay_frames.png`：第 0、15、30、60、120、300 轮的快照；第 0 轮基本是乱的，第 120 轮验证准确率最高，到 300 轮训练准确率还在涨但验证没再涨。

## 数据和依赖

- 数据：`sklearn.datasets.load_iris`，不用另外下载。
- `data/` 里两个文件是课程给的，扩展要用。
- 依赖见 `requirements.txt`：numpy、matplotlib、scikit-learn、Pillow。

## 已知问题

- 扩展的图用的是标准化后的坐标（因为给的权重是在标准化数据上训练的），所以横纵轴是 −1.5 到 1.5 这种数，不是厘米。
- 3D 图的角度是固定的，旋转视角要自己改 `view_init`。
- 随机森林的概率图有锯齿，原因是叶子划分是阶梯函数，我没有做平滑。
