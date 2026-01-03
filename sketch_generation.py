import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
from scipy.spatial.distance import cdist


# 1. 全局配置 (CONFIG)
class CONFIG:
    # --- 基础路径 ---
    DATA_ROOT = "./QuickDraw_generation"

    # --- Task A 路径 (用于计算准确率) ---
    TASK_A_IMG_PATH = "./QuickDraw414k/picture_files/train"
    TASK_A_MODEL_PATH = "./HISTORY_MODELS/model_15.pth"

    # --- 结果保存 ---
    MODEL_SAVE_PATH = "./SAVED_GEN_MODELS"
    RESULTS_PATH = "./GEN_RESULTS"

    # --- 类别设置 ---
    SELECTED_CLASSES = ["airplane", "cat", "bus", "fish", "pig"]
    NUM_CLASSES = len(SELECTED_CLASSES)

    # --- 模型参数 ---
    MAX_SEQ_LEN = 100
    INPUT_DIM = 5
    ENC_HIDDEN_SIZE = 256
    DEC_HIDDEN_SIZE = 512
    LATENT_DIM = 128

    # --- 训练参数 ---
    BATCH_SIZE = 64
    NUM_EPOCHS = 30
    LEARNING_RATE = 1e-3

    # 防止画直线
    KL_WEIGHT = 0.1  # 降低 KL 权重
    XY_LOSS_WEIGHT = 100.0  # 提高坐标 Loss 权重
    WORD_DROPOUT_PROB = 0.2  # 强制模型依赖 Latent z

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


os.makedirs(CONFIG.MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(CONFIG.RESULTS_PATH, exist_ok=True)

print(f"Running on device: {CONFIG.DEVICE}")


# 2. 辅助工具
def sketch_normalize(sketch):
    sketch = np.nan_to_num(sketch)
    # 直接除以固定数值，将范围控制在 -2 ~ 2 之间
    sketch[:, 0:2] = sketch[:, 0:2] / 50.0
    return sketch


def points3to5(sketch, max_len):
    seq_len = len(sketch)
    result = np.zeros((max_len, 5), dtype=np.float32)
    if seq_len > max_len:
        sketch = sketch[:max_len]
        seq_len = max_len
    result[:seq_len, 0:2] = sketch[:, 0:2]
    pen_origin = sketch[:, 2]
    result[:seq_len, 2] = 1 - pen_origin
    result[:seq_len, 3] = pen_origin
    if seq_len < max_len:
        result[seq_len:, 4] = 1
        result[seq_len:, 0:2] = 0
    else:
        result[-1, 2:] = 0
        result[-1, 4] = 1
    return result, seq_len


def vector_to_raster(vector_seq, size=224, line_width=2):
    """矢量转栅格图，用于可视化和分类器输入"""
    if isinstance(vector_seq, torch.Tensor):
        vector_seq = vector_seq.cpu().numpy()

    strokes = vector_seq[:, :2]
    states = vector_seq[:, 2:]

    # 反归一化
    strokes = strokes * 50.0

    abs_strokes = np.cumsum(strokes, axis=0)
    min_xy = np.min(abs_strokes, axis=0)
    max_xy = np.max(abs_strokes, axis=0)
    scale_factor = max(max_xy[0] - min_xy[0], max_xy[1] - min_xy[1], 1e-4)

    normalized_strokes = (abs_strokes - min_xy) / scale_factor
    normalized_strokes = normalized_strokes * (size * 0.8) + (size * 0.1)

    # 白底黑线 (255 -> 0)
    canvas = np.ones((size, size, 3), dtype=np.uint8) * 255
    start_x, start_y = normalized_strokes[0]

    for i in range(1, len(normalized_strokes)):
        end_x, end_y = normalized_strokes[i]
        end_x = np.clip(end_x, 0, size - 1)
        end_y = np.clip(end_y, 0, size - 1)
        start_x = np.clip(start_x, 0, size - 1)
        start_y = np.clip(start_y, 0, size - 1)

        p_state = np.argmax(states[i - 1])
        if p_state == 0:
            cv2.line(canvas, (int(start_x), int(start_y)), (int(end_x), int(end_y)), (0, 0, 0), line_width)
        elif p_state == 2:
            break
        start_x, start_y = end_x, end_y
    return canvas


def get_task_a_class_map(task_a_img_path):
    """获取 Task A 的类别 ID 映射"""
    if not os.path.exists(task_a_img_path):
        return {}
    classes = sorted(os.listdir(task_a_img_path))
    return {cls_name: i for i, cls_name in enumerate(classes)}


# 3. 数据集
class SketchGenerationDataset(Dataset):
    def __init__(self, mode='train'):
        self.data = []
        self.labels = []
        for label_idx, class_name in enumerate(CONFIG.SELECTED_CLASSES):
            file_path = os.path.join(CONFIG.DATA_ROOT, f"{class_name}.npz")
            if not os.path.exists(file_path): continue
            try:
                loaded = np.load(file_path, allow_pickle=True, encoding='latin1')
                raw_data = loaded['train'] if mode == 'train' else loaded['test']
                limit = 5000 if mode == 'train' else 500
                raw_data = raw_data[:limit]
                for sketch in raw_data:
                    sketch = sketch.astype(np.float32)
                    sketch = sketch_normalize(sketch)
                    sketch_5pt, _ = points3to5(sketch, CONFIG.MAX_SEQ_LEN)
                    self.data.append(sketch_5pt)
                    self.labels.append(label_idx)
                print(f"  [{mode}] 已加载 {class_name}: {len(raw_data)}")
            except:
                pass

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {'data': torch.from_numpy(self.data[idx]), 'label': torch.tensor(self.labels[idx], dtype=torch.long)}


# 4. 模型 (C-VAE)
class SketchCVAE(nn.Module):
    def __init__(self):
        super(SketchCVAE, self).__init__()
        self.lstm_enc = nn.LSTM(CONFIG.INPUT_DIM, CONFIG.ENC_HIDDEN_SIZE, bidirectional=True, batch_first=True)
        self.fc_mu = nn.Linear(CONFIG.ENC_HIDDEN_SIZE * 2, CONFIG.LATENT_DIM)
        self.fc_logvar = nn.Linear(CONFIG.ENC_HIDDEN_SIZE * 2, CONFIG.LATENT_DIM)
        self.class_emb = nn.Embedding(CONFIG.NUM_CLASSES, CONFIG.LATENT_DIM)
        self.fc_z_to_hc = nn.Linear(CONFIG.LATENT_DIM * 2, CONFIG.DEC_HIDDEN_SIZE * 2)
        self.lstm_dec = nn.LSTM(CONFIG.INPUT_DIM + CONFIG.LATENT_DIM * 2, CONFIG.DEC_HIDDEN_SIZE, batch_first=True)
        self.fc_out = nn.Linear(CONFIG.DEC_HIDDEN_SIZE, 5)

    def encode(self, x):
        _, (h_n, _) = self.lstm_enc(x)
        h = torch.cat((h_n[-2], h_n[-1]), dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, labels):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        c = self.class_emb(labels)
        z_cond = torch.cat([z, c], dim=1)
        hc = self.fc_z_to_hc(z_cond)
        h_0, c_0 = torch.chunk(hc, 2, dim=1)
        h_0, c_0 = h_0.unsqueeze(0).contiguous(), c_0.unsqueeze(0).contiguous()

        batch_size = x.size(0)
        sos = torch.zeros(batch_size, 1, 5).to(x.device)
        sos[:, :, 2] = 1
        dec_input_seq = torch.cat([sos, x[:, :-1, :]], dim=1)

        if self.training and CONFIG.WORD_DROPOUT_PROB > 0:
            mask = torch.bernoulli(
                torch.ones(batch_size, dec_input_seq.size(1), 1) * (1 - CONFIG.WORD_DROPOUT_PROB)).to(x.device)
            dec_input_seq = dec_input_seq * mask

        z_cond_exp = z_cond.unsqueeze(1).repeat(1, dec_input_seq.size(1), 1)
        dec_input_comb = torch.cat([dec_input_seq, z_cond_exp], dim=2)
        out, _ = self.lstm_dec(dec_input_comb, (h_0, c_0))
        return self.fc_out(out), mu, logvar

    def generate(self, z, labels, max_len=None):
        if max_len is None: max_len = CONFIG.MAX_SEQ_LEN
        batch_size = z.size(0)
        c = self.class_emb(labels)
        z_cond = torch.cat([z, c], dim=1)
        hc = self.fc_z_to_hc(z_cond)
        h, c = torch.chunk(hc, 2, dim=1)
        h, c = h.unsqueeze(0).contiguous(), c.unsqueeze(0).contiguous()

        curr = torch.zeros(batch_size, 1, 5).to(z.device)
        curr[:, :, 2] = 1
        outputs = []
        for _ in range(max_len):
            rnn_in = torch.cat([curr, z_cond.unsqueeze(1)], dim=2)
            out, (h, c) = self.lstm_dec(rnn_in, (h, c))
            pred = self.fc_out(out)

            next_in = pred.clone()
            p_idx = torch.argmax(pred[:, :, 2:], dim=2)
            next_in[:, :, 2:] = F.one_hot(p_idx, 3).float()
            outputs.append(next_in)
            curr = next_in
        return torch.cat(outputs, dim=1)


def vae_loss_fn(recon_x, x, mu, logvar, kl_weight):
    # 放大坐标 Loss
    loss_xy = F.mse_loss(recon_x[:, :, :2], x[:, :, :2], reduction='mean') * CONFIG.XY_LOSS_WEIGHT

    target_p = torch.argmax(x[:, :, 2:], dim=2).reshape(-1)
    pred_p = recon_x[:, :, 2:].reshape(-1, 3)
    loss_p = F.cross_entropy(pred_p, target_p)
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)

    return loss_xy + loss_p + kl_weight * kld, loss_xy, loss_p, kld


# 5. Task A 分类器
class SimpleSketchCNN(nn.Module):
    def __init__(self, num_classes=345):
        super(SimpleSketchCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)), nn.Flatten(),
            nn.Linear(512 * 7 * 7, 2048), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(2048, 1024), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# 6. 评估逻辑 (DTW + Accuracy)
def calculate_dtw(seq1, seq2):
    seq1 = seq1[~np.all(seq1 == 0, axis=1)]
    seq2 = seq2[~np.all(seq2 == 0, axis=1)]
    if len(seq1) == 0 or len(seq2) == 0: return 0.0
    dists = cdist(seq1, seq2, metric='euclidean')
    n, m = len(seq1), len(seq2)
    dtw = np.zeros((n + 1, m + 1))
    dtw.fill(np.inf)
    dtw[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = dists[i - 1, j - 1]
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
    return dtw[n, m] / (n + m)


def evaluate_metrics(gen_model, val_loader, clf_model=None, task_a_map=None):
    gen_model.eval()
    if clf_model: clf_model.eval()

    total_dtw = 0.0
    correct_class = 0
    total_samples = 0
    total_gen = 0

    print("\n>>> 开始评估 (DTW & Accuracy)...")
    with torch.no_grad():
        for batch in val_loader:
            data = batch['data'].to(CONFIG.DEVICE)
            labels = batch['label'].to(CONFIG.DEVICE)
            bs = data.size(0)
            total_samples += bs

            # --- Metric 1: DTW (Reconstruction) ---
            recon, _, _ = gen_model(data, labels)
            orig_np = data.cpu().numpy()[:, :, :2]
            pred_np = recon.cpu().numpy()[:, :, :2]
            for i in range(bs):
                total_dtw += calculate_dtw(orig_np[i], pred_np[i])

            # --- Metric 2: Generation Accuracy ---
            if clf_model and task_a_map:
                z = torch.randn(bs, CONFIG.LATENT_DIM).to(CONFIG.DEVICE)
                gen_seqs = gen_model.generate(z, labels)

                imgs = []
                target_ids = []
                for i in range(bs):
                    # 矢量转图片
                    img = vector_to_raster(gen_seqs[i].cpu().numpy(), size=224)
                    # 转 Tensor 并预处理 (和 Task A 保持一致: /255 -> Normalize)
                    img_t = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
                    img_t = (img_t - 0.5) / 0.5
                    imgs.append(img_t)

                    # 映射 Label
                    cls_name = CONFIG.SELECTED_CLASSES[labels[i].item()]
                    target_ids.append(task_a_map.get(cls_name, -1))

                imgs_t = torch.stack(imgs).to(CONFIG.DEVICE)
                target_t = torch.tensor(target_ids).to(CONFIG.DEVICE)

                outputs = clf_model(imgs_t)
                preds = torch.argmax(outputs, dim=1)

                valid = target_t != -1
                if valid.sum() > 0:
                    correct_class += (preds[valid] == target_t[valid]).sum().item()
                    total_gen += valid.sum().item()

            if total_samples >= 200: break

    print(f"  [Metric 1] Avg DTW: {total_dtw / total_samples:.4f}")
    if clf_model and total_gen > 0:
        print(f"  [Metric 2] Gen Accuracy: {correct_class / total_gen * 100:.2f}%")

    gen_model.train()


# 7. 主程序
def main():
    train_ds = SketchGenerationDataset(mode='train')
    valid_ds = SketchGenerationDataset(mode='valid')
    train_loader = DataLoader(train_ds, batch_size=CONFIG.BATCH_SIZE, shuffle=True, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=CONFIG.BATCH_SIZE, shuffle=False, drop_last=True)

    gen_model = SketchCVAE().to(CONFIG.DEVICE)
    optimizer = optim.Adam(gen_model.parameters(), lr=CONFIG.LEARNING_RATE)

    # 加载 Task A 分类器
    clf_model = None
    task_a_map = get_task_a_class_map(CONFIG.TASK_A_IMG_PATH)
    if task_a_map and os.path.exists(CONFIG.TASK_A_MODEL_PATH):
        try:
            # 假设 Task A 是 345 类
            clf = SimpleSketchCNN(num_classes=len(task_a_map)).to(CONFIG.DEVICE)
            ckpt = torch.load(CONFIG.TASK_A_MODEL_PATH, map_location=CONFIG.DEVICE)
            clf.load_state_dict(ckpt['model_state_dict'])
            clf_model = clf
            print("✅ Task A 分类器已加载。")
        except Exception as e:
            print(f"⚠️ 分类器加载失败: {e}")
    else:
        print("⚠️ 未找到 Task A 模型或数据路径，跳过 Accuracy 评估。")

    print(f"\n=== Start Training | XY Weight: {CONFIG.XY_LOSS_WEIGHT} ===")

    for epoch in range(CONFIG.NUM_EPOCHS):
        total_loss = 0
        l_xy_sum, l_p_sum, l_kl_sum = 0, 0, 0

        # KL 退火
        if epoch < 5:
            curr_kl_w = 0.0
        else:
            curr_kl_w = min(CONFIG.KL_WEIGHT, (epoch - 5) / 20.0 * CONFIG.KL_WEIGHT)

        for batch in train_loader:
            data = batch['data'].to(CONFIG.DEVICE)
            labels = batch['label'].to(CONFIG.DEVICE)

            optimizer.zero_grad()
            recon, mu, logvar = gen_model(data, labels)
            loss, l_xy, l_p, l_kl = vae_loss_fn(recon, data, mu, logvar, curr_kl_w)

            loss.backward()
            nn.utils.clip_grad_norm_(gen_model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            l_xy_sum += l_xy.item()
            l_p_sum += l_p.item()
            l_kl_sum += l_kl.item()

        print(f"Epoch {epoch + 1} | Loss: {total_loss / len(train_loader):.4f} "
              f"(XY: {l_xy_sum / len(train_loader):.4f}, P: {l_p_sum / len(train_loader):.4f})")

        if (epoch + 1) % 5 == 0:
            torch.save(gen_model.state_dict(), os.path.join(CONFIG.MODEL_SAVE_PATH, f"gen_model_ep{epoch + 1}.pth"))

            gen_model.eval()
            with torch.no_grad():
                # 生成可视化
                for idx, name in enumerate(CONFIG.SELECTED_CLASSES):
                    z = torch.randn(1, CONFIG.LATENT_DIM).to(CONFIG.DEVICE)
                    lbl = torch.tensor([idx]).to(CONFIG.DEVICE)
                    gen_seq = gen_model.generate(z, lbl)
                    canvas = vector_to_raster(gen_seq.squeeze(0))
                    cv2.imwrite(os.path.join(CONFIG.RESULTS_PATH, f"ep{epoch + 1}_{name}.png"), canvas)

            # 评估
            evaluate_metrics(gen_model, valid_loader, clf_model, task_a_map)
            gen_model.train()


if __name__ == "__main__":
    main()