import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from data_loader import VCTKDataset, mel_transform
from models import SpeakerEncoderCNN
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

# Единая конфигурация
CONFIG = {
    "data_path": "./data/VCTK-Corpus",
    "epochs": 3,
    "batch_size": 64,
    "learning_rate": 0.001,
    "embedding_dim": 128,
    "triplet_margin": 0.5,
    "train_split_ratio": 0.8,
    "experiment_name": "speaker_verification_cnn_v1",
    "limit_data": 2000  # Ограничение для скорости
}

def save_plots(train_losses, val_losses):
    """Сохранение графика потерь"""
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('learning_curve.png')
    plt.show()

def train():
    # Используем CONFIG
    writer = SummaryWriter(f"runs/{CONFIG['experiment_name']}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Загрузка данных
    print("Loading dataset...")
    full_dataset = VCTKDataset(data_path=CONFIG["data_path"], transform=mel_transform)
    
    if CONFIG["limit_data"] and CONFIG["limit_data"] < len(full_dataset):
        indices = list(range(CONFIG["limit_data"]))
        full_dataset = Subset(full_dataset, indices)
        print(f"Data limited to {CONFIG['limit_data']} samples.")

    train_size = int(CONFIG["train_split_ratio"] * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2)
    
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    # 2. Инициализация модели
    sample_spec, _, _ = train_ds[0]
    input_shape = sample_spec.shape[1:]
    model = SpeakerEncoderCNN(input_shape=input_shape, embedding_dim=CONFIG["embedding_dim"]).to(device)
    
    criterion = torch.nn.TripletMarginLoss(margin=CONFIG["triplet_margin"])
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    
    history = {"train_loss": [], "val_loss": []}

    # 3. Цикл обучения
    print("Starting training...")
    for epoch in range(CONFIG["epochs"]):
        model.train()
        total_train_loss = 0
        for i, (anchor, positive, negative) in enumerate(train_loader):
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            
            optimizer.zero_grad()
            a_emb, p_emb, n_emb = model(anchor), model(positive), model(negative)
            loss = criterion(a_emb, p_emb, n_emb)
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            if i % 10 == 0:
                print(f"Epoch {epoch+1}/{CONFIG['epochs']} | Batch {i}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_train_loss = total_train_loss / len(train_loader)

        # Валидация
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for a, p, n in val_loader:
                a, p, n = a.to(device), p.to(device), n.to(device)
                v_a, v_p, v_n = model(a), model(p), model(n)
                total_val_loss += criterion(v_a, v_p, v_n).item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        
        print(f"==> Epoch {epoch+1} Summary: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Loss/validation', avg_val_loss, epoch)

    # 4. Финал
    save_plots(history["train_loss"], history["val_loss"])
    torch.save(model.state_dict(), "speaker_encoder.pth")
    writer.close()
    print("Training finished. Model saved as 'speaker_encoder.pth'.")

if __name__ == "__main__":
    train()
