"""
=============================================================================
  Variational Autoencoder (VAE) 教学程序
  ─────────────────────────────────────
  数据集: MNIST 手写数字 (28×28 灰度图)
  潜空间: 32 维 (用 PCA / t-SNE 降到 2D 可视化)

  数值稳定性:
    - Decoder 输出 raw logits, 用 BCEWithLogitsLoss (log-sum-exp) 避免 log(0)
    - logvar 钳位到 [-20, 20], 防止 exp() 溢出

  可视化面板 (训练过程中实时更新):
    ① 损失曲线    — 重构损失 + KL 散度
    ② 重构对比    — 原图 vs 重构图
    ③ 潜空间分布  — 测试集编码后的 2D 散点图 (PCA/t-SNE, 按数字类别着色)
    ④ 潜空间采样  — 沿 PCA 主方向网格解码, 展示生成效果

  训练结束后进入交互模式: 在 PCA 主方向平面上点击生成图像
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import platform
import subprocess
import tempfile
import os
from sklearn.decomposition import PCA

# ─── 中文字体配置 ─────────────────────────────────────────────────────────────
if platform.system() == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['STHeiti', 'Songti SC', 'Arial Unicode MS']
elif platform.system() == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# ─── 超参数 ──────────────────────────────────────────────────────────────────
LATENT_DIM = 32         # 潜空间维度 (32维, 用 PCA/t-SNE 降维可视化)
HIDDEN_DIM = 256        # 隐藏层维度
BATCH_SIZE = 128        # 批次大小
EPOCHS = 30             # 训练轮数
LR = 1e-3               # 学习率
TSNE_EVERY = 5          # 每隔 N 个 epoch 运行一次 t-SNE (耗时操作)

def _get_device():
    """自动选择最佳计算设备: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = _get_device()


# =============================================================================
# 1. VAE 模型定义
# =============================================================================
class VAE(nn.Module):
    """
    变分自编码器 (Variational Autoencoder)

    编码器: x → h → (μ, log σ²)
    重参数化: z = μ + σ · ε,  ε ~ N(0, I)
    解码器: z → h → x̂
    """

    def __init__(self, input_dim=784, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM):
        super().__init__()
        # ── 编码器 ──
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)       # 均值 μ
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)   # 对数方差 log σ²

        # ── 解码器 ──
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
            # 不加 Sigmoid: 输出 raw logits, 配合 BCEWithLogitsLoss 保证数值稳定
        )

    def encode(self, x):
        """编码: 输入 → (μ, log σ²)"""
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        """
        重参数化技巧 (Reparameterization Trick)
        ────────────────────────────────────────
        为什么需要? 采样操作不可导, 无法反向传播.
        技巧: z = μ + σ · ε,  其中 ε ~ N(0, I)
        这样梯度可以通过 μ 和 σ 传播.
        """
        logvar = torch.clamp(logvar, min=-20, max=20)  # 防止 exp() 溢出
        std = torch.exp(0.5 * logvar)   # σ = exp(0.5 · log σ²)
        eps = torch.randn_like(std)     # ε ~ N(0, I)
        return mu + std * eps

    def decode(self, z):
        """解码: 潜变量 z → logits (未经 sigmoid)"""
        return self.decoder(z)

    def decode_to_image(self, z):
        """解码并应用 sigmoid, 用于可视化 (非训练用途)"""
        return torch.sigmoid(self.decoder(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar


def vae_loss(x_recon, x, mu, logvar):
    """
    VAE 损失函数 = 重构损失 + KL 散度
    ─────────────────────────────────
    重构损失: BCE(x̂, x)  — 衡量重构质量
    KL 散度:  KL(q(z|x) || p(z))  — 使后验逼近先验 N(0, I)
             = -0.5 · Σ(1 + log σ² - μ² - σ²)
    """
    recon_loss = 1.0 * F.binary_cross_entropy_with_logits(x_recon, x, reduction='sum')
    #kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    kl_loss = -0.1 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss, kl_loss


# =============================================================================
# 2. 数据加载
# =============================================================================
def load_data():
    transform = transforms.ToTensor()  # 将图像转为 [0,1] 张量
    # 使用备用镜像以避免下载失败
    datasets.MNIST.mirrors = [
        'https://ossci-datasets.s3.amazonaws.com/mnist/',
        'https://storage.googleapis.com/cvdf-datasets/mnist/',
    ] + datasets.MNIST.mirrors
    train_set = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST('./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


# =============================================================================
# 2.5 潜空间降维工具
# =============================================================================
def compute_latent_pca(model, test_loader, device):
    """
    编码测试集 + PCA 降维.
    ─────────────────────
    返回:
        zs       — (N, LATENT_DIM) 全部编码均值
        labels   — (N,) 数字标签
        pca      — 拟合好的 PCA 对象 (含 components_, mean_ 等)
        z_mean   — (LATENT_DIM,) 潜变量均值向量
        z_pca_2d — (N, 2) PCA 投影到 2D 的坐标
    """
    model.eval()
    zs_list, labels_list = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.view(-1, 784).to(device)
            mu, _ = model.encode(x)
            zs_list.append(mu.cpu().numpy())
            labels_list.append(y.numpy())
    zs = np.concatenate(zs_list)
    labels = np.concatenate(labels_list)

    # 过滤 NaN/Inf，防止 PCA 协方差矩阵 (X.T @ X) 溢出
    finite_mask = np.isfinite(zs).all(axis=1)
    if not finite_mask.all():
        n_bad = (~finite_mask).sum()
        print(f"    ⚠ 过滤 {n_bad} 个 NaN/Inf 潜向量 (共 {len(zs)})")
        zs = zs[finite_mask]
        labels = labels[finite_mask]

    zs = zs.astype(np.float64)   # float32 → float64, 防止 PCA X.T@X 溢出
    z_mean = zs.mean(axis=0)

    pca = PCA(n_components=2)
    z_pca_2d = pca.fit_transform(zs)
    return zs, labels, pca, z_mean, z_pca_2d


# t-SNE 缓存 (避免每个 epoch 都重算)
_tsne_cache = {'zs_2d': None, 'labels': None, 'epoch': 0}


def _run_tsne_subprocess(zs, n_sub=5000, perplexity=30, max_iter=500):
    """
    在独立子进程中运行 t-SNE, 避免与 MPS Metal 后端冲突.
    ──────────────────────────────────────────────────────
    MPS 环境下直接调用 sklearn t-SNE 会 segfault (Metal + OpenBLAS 冲突).
    解决方案: 把 numpy 数据写入临时文件, 用 subprocess 启动全新 Python 进程
    执行 t-SNE, 结果写回临时文件后读取. 子进程完全独立, 不继承 MPS 状态.
    """
    idx = np.random.choice(len(zs), min(n_sub, len(zs)), replace=False)
    zs_sub = zs[idx]

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, 'zs_in.npy')
        out_path = os.path.join(tmpdir, 'zs_out.npy')
        np.save(in_path, zs_sub)

        script = f"""
import numpy as np
from sklearn.manifold import TSNE
zs = np.load("{in_path}")
tsne = TSNE(n_components=2, perplexity={perplexity}, random_state=42, max_iter={max_iter})
zs_2d = tsne.fit_transform(zs)
np.save("{out_path}", zs_2d)
"""
        result = subprocess.run(
            ['python', '-c', script],
            capture_output=True, timeout=60
        )
        if result.returncode != 0 or not os.path.exists(out_path):
            return None, idx  # 失败时返回 None, 调用方回退到 PCA
        return np.load(out_path), idx


# =============================================================================
# 3. 可视化函数
# =============================================================================
def setup_figure():
    """创建 4 面板可视化窗口"""
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'VAE 教学可视化 (dim={LATENT_DIM}) — MNIST',
                 fontsize=16, fontweight='bold')
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3)

    ax_loss = fig.add_subplot(gs[0, 0])         # 损失曲线
    ax_recon = fig.add_subplot(gs[0, 1])         # 重构对比
    ax_latent = fig.add_subplot(gs[1, 0])        # 潜空间分布
    ax_sample = fig.add_subplot(gs[1, 1])        # 潜空间采样网格

    plt.ion()  # 开启交互模式
    fig.show()
    return fig, ax_loss, ax_recon, ax_latent, ax_sample


def plot_losses(ax, epoch_list, recon_losses, kl_losses, total_losses):
    """面板①: 绘制训练损失曲线"""
    ax.clear()
    ax.plot(epoch_list, recon_losses, 'b-o', markersize=3, label='重构损失 (BCE)')
    ax.plot(epoch_list, kl_losses, 'r-o', markersize=3, label='KL 散度')
    ax.plot(epoch_list, total_losses, 'k-o', markersize=3, label='总损失', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (per sample)')
    ax.set_title('① 训练损失曲线')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def plot_reconstruction(ax, originals, reconstructions, n=8):
    """面板②: 原图 vs 重构图对比"""
    ax.clear()
    # 上排: 原图, 下排: 重构
    comparison = torch.cat([originals[:n], reconstructions[:n]])
    grid = comparison.view(2 * n, 1, 28, 28).cpu().detach()
    # 拼成一张大图: 2行 n列
    img = np.zeros((2 * 28 + 4, n * 28 + (n - 1) * 2))
    for i in range(2):
        for j in range(n):
            idx = i * n + j
            img[i * 30: i * 30 + 28, j * 30: j * 30 + 28] = grid[idx, 0].numpy()
    ax.imshow(img, cmap='gray', vmin=0, vmax=1)
    ax.set_title('② 重构对比 (上: 原图 / 下: 重构)')
    ax.axis('off')


def plot_latent_space(ax, epoch, z_pca_2d, labels, zs=None):
    """
    面板③: 潜空间 2D 散点图
    ──────────────────────
    高维时: 每 TSNE_EVERY 个 epoch 用 t-SNE (在独立子进程中运行, 兼容 MPS).
    其余 epoch 复用缓存; 首次 / t-SNE 失败时用 PCA 兜底.
    """
    ax.clear()

    if LATENT_DIM <= 2:
        # 低维: 直接使用原始坐标
        zs_2d = z_pca_2d
        xlabel, ylabel = '$z_1$', '$z_2$'
        method = ''
    elif epoch % TSNE_EVERY == 0 and zs is not None:
        # t-SNE: 在子进程中运行 (兼容 MPS)
        print(f"    ⏳ 正在计算 t-SNE (子进程, ~5000 点) ...")
        zs_2d_result, idx = _run_tsne_subprocess(zs)
        if zs_2d_result is not None:
            zs_2d = zs_2d_result
            labels = labels[idx]
            _tsne_cache['zs_2d'] = zs_2d
            _tsne_cache['labels'] = labels
            _tsne_cache['epoch'] = epoch
            xlabel, ylabel = 't-SNE 1', 't-SNE 2'
            method = ' (t-SNE)'
            print(f"    ✓ t-SNE 完成")
        else:
            # t-SNE 子进程失败, 回退到 PCA
            print(f"    ⚠ t-SNE 失败, 使用 PCA")
            zs_2d = z_pca_2d
            xlabel, ylabel = 'PC1', 'PC2'
            method = ' (PCA)'
    elif _tsne_cache['zs_2d'] is not None:
        zs_2d = _tsne_cache['zs_2d']
        labels = _tsne_cache['labels']
        xlabel, ylabel = 't-SNE 1', 't-SNE 2'
        method = f' (t-SNE@ep{_tsne_cache["epoch"]})'
    else:
        # 首次且非 t-SNE epoch: 用 PCA
        zs_2d = z_pca_2d
        xlabel, ylabel = 'PC1', 'PC2'
        method = ' (PCA)'

    scatter = ax.scatter(zs_2d[:, 0], zs_2d[:, 1], c=labels, cmap='tab10',
                         s=2, alpha=0.5, vmin=0, vmax=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f'③ 潜空间分布{method}')
    # 添加颜色条标注
    if not hasattr(ax, '_colorbar_added'):
        cbar = plt.colorbar(scatter, ax=ax, ticks=range(10))
        cbar.set_label('数字类别')
        ax._colorbar_added = True


def plot_latent_grid(ax, model, device, pca, z_mean, n=15, z_range=3):
    """
    面板④: 潜空间采样网格
    ──────────────────────
    沿 PCA 前 2 个主成分方向扫描:
      z = z_mean + α · pc1 + β · pc2,  α,β ∈ [-z_range, z_range]

    PCA 方向 = 潜空间中数据变化最大的方向,
    扫描它们展示最有意义的形态变化.
    """
    ax.clear()
    model.eval()

    pc1 = pca.components_[0]  # (LATENT_DIM,)
    pc2 = pca.components_[1]  # (LATENT_DIM,)
    alphas = np.linspace(-z_range, z_range, n)
    betas = np.linspace(-z_range, z_range, n)

    canvas = np.zeros((n * 28, n * 28))
    with torch.no_grad():
        for i, beta in enumerate(reversed(betas)):    # y 轴从上到下
            for j, alpha in enumerate(alphas):
                z_np = z_mean + alpha * pc1 + beta * pc2
                z = torch.tensor(z_np[np.newaxis, :],
                                 dtype=torch.float32).to(device)
                x_gen = model.decode_to_image(z).cpu().view(28, 28).numpy()
                canvas[i * 28: (i + 1) * 28, j * 28: (j + 1) * 28] = x_gen

    ax.imshow(canvas, cmap='gray', vmin=0, vmax=1,
              extent=[-z_range, z_range, -z_range, z_range])
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('④ 潜空间网格 (PCA 主方向)')
    ax.grid(True, alpha=0.15)


# =============================================================================
# 4. 交互模式: 在 PCA 主方向平面上点击生成图像
# =============================================================================
def interactive_mode(model, test_loader, device):
    """
    训练结束后点击潜空间生成图像.
    高维时: 在 PCA 前 2 主成分构成的平面上点击,
    点击坐标 (α, β) 映射回完整 32 维 z:
      z = z_mean + α · pc1 + β · pc2
    """
    print("\n" + "=" * 60)
    print("  进入交互模式: 在 PCA 主方向平面上点击以生成图像")
    print("  关闭窗口退出")
    print("=" * 60)

    # 计算 PCA
    _, _, pca, z_mean, _ = compute_latent_pca(model, test_loader, device)
    pc1 = pca.components_[0]
    pc2 = pca.components_[1]

    fig, (ax_latent, ax_gen) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('交互模式: 点击 PCA 平面生成图像', fontsize=14, fontweight='bold')

    # 左侧: PCA 主方向采样网格作为背景
    model.eval()
    n, z_range = 20, 3
    alphas = np.linspace(-z_range, z_range, n)
    betas = np.linspace(-z_range, z_range, n)
    canvas = np.zeros((n * 28, n * 28))
    with torch.no_grad():
        for i, beta in enumerate(reversed(betas)):
            for j, alpha in enumerate(alphas):
                z_np = z_mean + alpha * pc1 + beta * pc2
                z = torch.tensor(z_np[np.newaxis, :],
                                 dtype=torch.float32).to(device)
                x_gen = model.decode_to_image(z).cpu().view(28, 28).numpy()
                canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = x_gen

    ax_latent.imshow(canvas, cmap='gray', vmin=0, vmax=1,
                     extent=[-z_range, z_range, -z_range, z_range])
    ax_latent.set_title('点击此处 (PCA 主方向)')
    ax_latent.set_xlabel('PC1')
    ax_latent.set_ylabel('PC2')

    # 右侧: 生成的大图
    ax_gen.set_title('生成结果')
    ax_gen.axis('off')
    gen_img = ax_gen.imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)

    # 红色十字标记点击位置
    marker, = ax_latent.plot([], [], 'r+', markersize=20, markeredgewidth=3)

    def on_click(event):
        if event.inaxes != ax_latent:
            return
        a, b = event.xdata, event.ydata
        marker.set_data([a], [b])

        with torch.no_grad():
            z_np = z_mean + a * pc1 + b * pc2
            z = torch.tensor(z_np[np.newaxis, :],
                             dtype=torch.float32).to(device)
            generated = model.decode_to_image(z).cpu().view(28, 28).numpy()
        gen_img.set_data(generated)
        ax_gen.set_title(f'生成结果  PC1={a:.2f}, PC2={b:.2f}')
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.ioff()
    plt.show()


# =============================================================================
# 5. 训练主循环
# =============================================================================
def train():
    print(f"设备: {DEVICE}")
    print(f"潜空间维度: {LATENT_DIM}")
    print(f"训练轮数: {EPOCHS}")
    print()

    # ── 加载数据 ──
    train_loader, test_loader = load_data()
    print(f"训练集: {len(train_loader.dataset)} 张图像")
    print(f"测试集: {len(test_loader.dataset)} 张图像")

    # ── 创建模型 ──
    model = VAE().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ── 初始化可视化 ──
    fig, ax_loss, ax_recon, ax_latent, ax_sample = setup_figure()

    epoch_list = []
    recon_losses_hist = []
    kl_losses_hist = []
    total_losses_hist = []

    # ── 取固定的测试样本用于重构对比 ──
    fixed_batch = next(iter(test_loader))
    fixed_x = fixed_batch[0][:16].view(-1, 784).to(DEVICE)

    # ── 训练循环 ──
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_recon, total_kl, n_samples = 0, 0, 0

        for batch_x, _ in train_loader:
            batch_x = batch_x.view(-1, 784).to(DEVICE)

            x_recon, mu, logvar = model(batch_x)
            recon_loss, kl_loss = vae_loss(x_recon, batch_x, mu, logvar)
            loss = recon_loss + kl_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n_samples += batch_x.size(0)

        # ── 记录损失 ──
        avg_recon = total_recon / n_samples
        avg_kl = total_kl / n_samples
        avg_total = avg_recon + avg_kl

        epoch_list.append(epoch)
        recon_losses_hist.append(avg_recon)
        kl_losses_hist.append(avg_kl)
        total_losses_hist.append(avg_total)

        print(f"Epoch {epoch:3d}/{EPOCHS}  |  "
              f"重构: {avg_recon:.2f}  KL: {avg_kl:.2f}  "
              f"总损失: {avg_total:.2f}")

        # ── 更新可视化 (每轮) ──
        model.eval()
        with torch.no_grad():
            fixed_recon_logits, _, _ = model(fixed_x)
            fixed_recon = torch.sigmoid(fixed_recon_logits)

        # PCA (每 epoch, 毫秒级)
        zs_all, labels_all, pca, z_mean, z_pca_2d = compute_latent_pca(
            model, test_loader, DEVICE
        )

        plot_losses(ax_loss, epoch_list, recon_losses_hist,
                    kl_losses_hist, total_losses_hist)
        plot_reconstruction(ax_recon, fixed_x, fixed_recon)
        plot_latent_space(ax_latent, epoch, z_pca_2d, labels_all, zs=zs_all)
        plot_latent_grid(ax_sample, model, DEVICE, pca, z_mean)

        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)

    print("\n训练完成!")
    plt.ioff()

    # ── 进入交互模式 ──
    interactive_mode(model, test_loader, DEVICE)


if __name__ == '__main__':
    train()
