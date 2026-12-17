"""MRNet Baseline Architecture for RSNA Knee Abnormality Detection.

Reference: Bien et al. (2018), 'Deep-learning-assisted diagnosis for knee magnetic
resonance imaging: Development and retrospective validation of MRNet', PLOS Medicine.

Adapted for multi-label classification across 12 knee abnormalities using
Sagittal, Coronal, and Axial planes.
"""

import torch
import torch.nn as nn
import timm


class MRNetPlaneBranch(nn.Module):
    """Extracts slice-level features with a 2D backbone and pools across slices."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        pool_type: str = "max",
    ) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,  # returns pooled feature vector per slice
        )
        self.feature_dim = self.encoder.num_features
        self.pool_type = pool_type

        if pool_type == "attention":
            self.attn = nn.Sequential(
                nn.Linear(self.feature_dim, 128),
                nn.Tanh(),
                nn.Linear(128, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for one anatomical plane.

        Args:
            x: Tensor of shape (B, S, C, H, W) where S is number of slices.

        Returns:
            Study-level plane embedding of shape (B, feature_dim).
        """
        b, s, c, h, w = x.shape
        x_flat = x.view(b * s, c, h, w)
        feats = self.encoder(x_flat)  # (B*S, D)
        feats = feats.view(b, s, self.feature_dim)  # (B, S, D)

        if self.pool_type == "max":
            pooled, _ = torch.max(feats, dim=1)
        elif self.pool_type == "mean":
            pooled = torch.mean(feats, dim=1)
        elif self.pool_type == "attention":
            weights = torch.softmax(self.attn(feats), dim=1)  # (B, S, 1)
            pooled = torch.sum(feats * weights, dim=1)
        else:
            raise ValueError(f"Unsupported pool_type: {self.pool_type}")

        return pooled


class MRNetMultiPlane(nn.Module):
    """Multi-plane MRNet combining Sagittal, Coronal, and Axial branches."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        num_classes: int = 12,
        pool_type: str = "max",
        drop_rate: float = 0.3,
        planes: tuple[str, ...] = ("sagittal", "coronal", "axial"),
    ) -> None:
        super().__init__()
        self.planes = planes
        self.branches = nn.ModuleDict(
            {
                plane: MRNetPlaneBranch(
                    backbone_name=backbone_name,
                    pretrained=pretrained,
                    pool_type=pool_type,
                )
                for plane in planes
            }
        )
        total_dim = sum(b.feature_dim for b in self.branches.values())
        self.head = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(total_dim, num_classes),
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass across available planes.

        Args:
            inputs: Dict mapping plane name -> tensor (B, S, C, H, W).

        Returns:
            Logits of shape (B, num_classes).
        """
        plane_embeds = [self.branches[p](inputs[p]) for p in self.planes]
        fused = torch.cat(plane_embeds, dim=1)
        return self.head(fused)
