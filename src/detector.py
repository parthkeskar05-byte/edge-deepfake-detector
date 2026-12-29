import torch
import torch.nn as nn
import numpy as np

class EdgeDeepfakeDetector(nn.Module):
    """
    Lightweight multimodal deepfake and audio spoofing detector
    optimized for edge deployment.
    """
    def __init__(self, num_classes=2):
        super(EdgeDeepfakeDetector, self).__init__()
        self.audio_encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)
        )
        self.video_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 16 + 32 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
            nn.Softmax(dim=1)
        )

    def forward(self, audio_feat, video_feat):
        # audio_feat: [batch, 1, time]
        # video_feat: [batch, 3, height, width]
        a = self.audio_encoder(audio_feat)
        a = torch.flatten(a, 1)

        v = self.video_encoder(video_feat)
        v = torch.flatten(v, 1)

        combined = torch.cat((a, v), dim=1)
        return self.classifier(combined)

if __name__ == "__main__":
    model = EdgeDeepfakeDetector()
    dummy_audio = torch.randn(1, 1, 1000)
    dummy_video = torch.randn(1, 3, 112, 112)
    output = model(dummy_audio, dummy_video)
    print("EdgeDeepfakeDetector initialized successfully. Output probabilities:", output.detach().numpy())
