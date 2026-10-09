import numpy as np
import torch
from torch import nn
from typing import Type, Union
from sparse2geo_stage1.modules.lvae.likelihoods import GaussianLikelihood
import torch.nn.functional as F


from sparse2geo_stage1.modules.lvae.utils import (
    crop_img_tensor,
    pad_img_tensor,
    compute_cl_loss,
    compute_kl_loss,
)
from sparse2geo_stage1.modules.lvae.layers import (
    TopDownLayer,
    BottomUpLayer,
    TopDownDeterministicResBlock,
    BottomUpDeterministicResBlock,
    BlurPool,
    FeatureSubsetSelectionLayer,
    EmptyFeatures,
    SegmentationHead,
    DenseSegmentationHead,
    DenseSDFHead,
)
from sparse2geo_stage1.config import LVAEConfig


class LadderVAE(nn.Module):
    def __init__(self, cfg: LVAEConfig):
        super().__init__()
        self.cfg = cfg

        self.n_layers = cfg.n_layers
        self.z_dims = cfg.z_dims
        self.blocks_per_layer = cfg.blocks_per_layer
        self.conv_mult = cfg.conv_mult

        # Standard convolution
        self.conv_type: Type[Union[nn.Conv2d, nn.Conv3d]] = getattr(
            nn, f"Conv{self.conv_mult}d"
        )
        self.up_conv_type: Type[Union[nn.ConvTranspose2d, nn.ConvTranspose3d]] = getattr(
            nn, f"ConvTranspose{self.conv_mult}d"
        )
        self.nonlin: Type[Union[nn.ReLU, nn.LeakyReLU, nn.ELU, nn.SELU]] = getattr(
            nn, cfg.nonlin
        )

        self.enable_top_down_residuals = cfg.enable_top_down_residuals
        self.skip_connections = cfg.skip_connections
        self.skip_connections_merge_type = cfg.skip_connections_merge_type
        self.batchnorm = cfg.use_batchnorm
        self.color_ch = cfg.color_channels
        self.n_filters = cfg.n_filters
        self.dropout = cfg.dropout
        self.learn_top_prior = cfg.learn_top_prior
        self.res_block_type = cfg.res_block_type
        self.use_gated_convs = cfg.use_gated_convs
        self.use_grad_checkpoint = cfg.grad_checkpoint
        self.mask_size = cfg.mask_size
        self.margin = cfg.margin
        self.n_components = cfg.n_components
        self.learnable_thetas = True
        self.feature_spatial_size = cfg.feature_spatial_size


        # Derived paramters
        self.input_array_shape = cfg.img_shape
        self.likelihood_form = "gaussian"

        assert self.conv_mult in [
            2,
            3,
        ], "Please specify correct conv layers dimension, 2 or 3"
        assert self.color_ch in [
            1,
            2,
            3,
        ], "Please specify correct number of input channels"

        self.build_architecture()

    def build_architecture(self):
        self.downsample = [1] * self.n_layers

        # Downsample by a factor of 2 at each downsampling operation
        self.overall_downscale_factor = np.power(2, sum(self.downsample))

        assert max(self.downsample) <= self.blocks_per_layer
        assert len(self.downsample) == self.n_layers

        # First bottom-up layer: change num channels + downsample by factor 2
        # unless we want to prevent this
        stride = 1
        self.first_bottom_up = nn.Sequential(
            self.conv_type(
                self.color_ch, self.n_filters, 5, padding=2, stride=1
            ),  # No stride here
            BlurPool(
                self.n_filters, stride=stride, dim=self.conv_mult
            ),  # Add BlurPool for downsampling
            self.nonlin(),
            BottomUpDeterministicResBlock(
                c_in=self.n_filters,
                c_out=self.n_filters,
                conv_mult=self.conv_mult,
                nonlin=self.nonlin,
                batchnorm=self.batchnorm,
                dropout=self.dropout,
                res_block_type=self.res_block_type,
                grad_checkpoint=self.use_grad_checkpoint,
            ),
        )

        # Init lists of layers
        self.top_down_layers = nn.ModuleList([])
        self.bottom_up_layers = nn.ModuleList([])
        self.feature_selection_layers = nn.ModuleList([])

        # Z dimensions for stochastic layers are downscaled by factor 2
        self.head_z_dims = int(
            self.input_array_shape[-1] / (2**self.n_layers)
        )  # if isotropic, better to get size of x

        for i in range(self.n_layers):
            # Whether this is the top layer
            is_top = i == self.n_layers - 1

            # Add bottom-up deterministic layer at level i.
            # It's a sequence of residual blocks (BottomUpDeterministicResBlock)
            # possibly with downsampling between them.
            new_layer = BottomUpLayer(
                layer_number=i,
                n_res_blocks=self.blocks_per_layer,
                n_filters=self.n_filters,
                downsampling_steps=self.downsample[i],
                conv_mult=self.conv_mult,
                nonlin=self.nonlin,
                batchnorm=self.batchnorm,
                dropout=self.dropout,
                res_block_type=self.res_block_type,
                gated=self.use_gated_convs,
                grad_checkpoint=self.use_grad_checkpoint,
            )
            self.bottom_up_layers.append(new_layer)

            if self.feature_spatial_size[i] > 0:
                # Add feature selection layer at level i.
                new_layer = FeatureSubsetSelectionLayer(
                    layer_number=i,
                    crop_size=self.feature_spatial_size[i],
                    enabled=True,
                )
                self.feature_selection_layers.append(new_layer)
            else:
                new_layer = EmptyFeatures()
                self.feature_selection_layers.append(new_layer)

            # Add top-down stochastic layer at level i.
            # FIXME: Review commented out parameters and reimplement
            self.top_down_layers.append(
                TopDownLayer(
                    layer_number=i,
                    z_dim=self.z_dims[i],
                    seg_head_dim=self.head_z_dims,
                    n_res_blocks=self.blocks_per_layer,
                    n_filters=self.n_filters,
                    is_top_layer=is_top,
                    downsampling_steps=self.downsample[i],
                    conv_mult=self.conv_mult,
                    nonlin=self.nonlin,
                    skip_connection_merge_type=self.skip_connections_merge_type,
                    batchnorm=self.batchnorm,
                    dropout=self.dropout,
                    enable_top_down_residual=self.enable_top_down_residuals[i],
                    skip_connection=self.skip_connections[i],
                    learn_top_prior=self.learn_top_prior,
                    top_prior_param_shape=self.get_top_prior_param_shape(
                        dim=self.conv_mult
                    ),
                    res_block_type=self.res_block_type,
                    gated=self.use_gated_convs,
                    grad_checkpoint=self.use_grad_checkpoint,
                    n_components=self.n_components,
                )
            )

        # Final top-down layer
        modules = list()
        for i in range(self.blocks_per_layer):
            modules.append(
                TopDownDeterministicResBlock(
                    c_in=self.n_filters,
                    c_out=self.n_filters,
                    conv_mult=self.conv_mult,
                    nonlin=self.nonlin,
                    batchnorm=self.batchnorm,
                    dropout=self.dropout,
                    res_block_type=self.res_block_type,
                    gated=self.use_gated_convs,
                    grad_checkpoint=self.use_grad_checkpoint,
                )
            )

        self.final_top_down = nn.Sequential(*modules)
        seg_channel = self.n_filters//2
        # Kept in the historical initialization order: its probabilities enter KL/JS.
        self.segmentation_head = SegmentationHead(
            in_channels=seg_channel,
            n_classes=self.n_components,
            conv_mult=self.conv_mult,
            hidden_channels=seg_channel,
            kernel=1,
            spatial_size=self.feature_spatial_size
        )
        self.dense_segmentation_head = DenseSegmentationHead(
            in_channels=self.n_filters,
            conv_mult=self.conv_mult,
            hidden_channels=self.n_filters,
            out_channels=self.n_components,
        )
        self.dense_sdf_head = DenseSDFHead(
            in_channels=self.n_filters,
            conv_mult=self.conv_mult,
            hidden_channels=self.n_filters,
            out_channels=1,
        )
        # Define likelihood
        self.likelihood = GaussianLikelihood(
            self.n_filters, self.color_ch, self.conv_mult
        )




    def forward(self, x, y=None, validation_mode=False):
        """
        Forward pass through the LVAE model.

        Args:
            x: Unmasked Image - Input tensor of shape (batch_size, channels, height, width)
            y: Optional labels tensor
            validation_mode: Whether we are in validation mode (used to mask input or not and compute losses)
        """

        # Defaults
        cl = torch.tensor(0.0, dtype=torch.float32, device=x.device)
        probabilities = torch.tensor(0.0, dtype=torch.float32, device=x.device)
        kl_layer = torch.tensor([], dtype=torch.float32, device=x.device)

        # TODO: Masking can also be handled outside the model (in LightningModule), but it would need to also move loss computation there
        # TODO: Find a way to also check it during validation (but not during prediction) to match original behaviour
        mask_input = self.training or validation_mode
        x_orig = x if mask_input else None
        x = self._mask_input(x) if mask_input else x

        img_size = x.size()[2:]
        # Pad input to make everything easier with conv strides
        x_pad = self.pad_input(x, self.conv_mult)
        # Bottom-up inference: return list of length n_layers (bottom to top)
        bu_values = self.bottomup_pass(x_pad)

        # Top-down inference/generation
        out, td_data = self.topdown_pass(y, bu_values)

        # Auxiliary class probabilities remain necessary for the final KL/JS term.
        logits, features = self.get_logits(td_data["mu"])

        probabilities = F.softmax(logits, dim=-1)
        

        dense_seg_logits = crop_img_tensor(self.dense_segmentation_head(out), img_size)
        dense_sdf = crop_img_tensor(self.dense_sdf_head(out), img_size)

        # Restore original image size
        out = crop_img_tensor(out, img_size)
        
        # If original (unmasked) input is given, use it for likelihood computation, otherwise use masked input
        ll, likelihood_info = self.likelihood(out, x_orig if mask_input else x)

        inpainting_loss = None
        if mask_input:
            # 3) inpainting loss is centre of -loglikelihood
            # FIXME: This "out" is not a dictionary.
            recons_sep = -ll
            inpainting_loss = self._centre_crop(recons_sep).mean()

        if self.training or validation_mode:  # TODO: Merge with above condition?
            # resulting kl shape: (batch_size, layers)

            cl = compute_cl_loss(
                mus=td_data["mu"], labels=y, margin=self.margin,
                learnable_thetas=self.learnable_thetas,
            )

            kl_layer = compute_kl_loss(
                td_data["posterior"],
                td_data["prior"],
                probabilities,
                label=y,
                conv_mult=self.conv_mult,
            )

        output = {
            "ll": ll,
            "z": td_data["z"],
            "posterior": td_data["posterior"],
            "prior": td_data["prior"],
            "mu": td_data["mu"],
            "kl_layer": kl_layer,
            "kl": torch.mean(kl_layer.mean()),
            "cl": cl,
            "out_mean": likelihood_info["mean"],
            "out_mode": likelihood_info["mode"],
            "out_sample": likelihood_info["sample"],
            "likelihood_params": likelihood_info["params"],
            "inpainting_loss": inpainting_loss,
            "class_probabilities": probabilities,
            "dense_seg_logits": dense_seg_logits,
            "dense_sdf": dense_sdf,
        }
        return output

    def bottomup_pass(self, x):
        # Bottom-up initial layer
        x = self.first_bottom_up(x)

        # Loop from bottom to top layer, store all deterministic nodes we
        # need in the top-down pass
        bu_values = []
        for i in range(self.n_layers):
            x = self.bottom_up_layers[i](x)
            bu_values.append(x)

        return bu_values

    def topdown_pass(self, label, bu_values):
        """Decode posterior samples conditioned on the input image."""
        # Sampled latent variables at each layer
        z = [None] * self.n_layers

        # KL divergence of each layer

        prior = [None] * self.n_layers
        posterior = [None] * self.n_layers
        mu = [None] * self.n_layers


        # log p(z) where z is the sample in the topdown pass

        # Top-down inference/generation loop
        out = None
        for i in reversed(range(self.n_layers)):
            bu_value = bu_values[i]

            # Input for skip connection
            skip_input = out  # TODO or out_pre_residual? or both?

            # Full top-down layer, including sampling and deterministic part
            out, _, aux = self.top_down_layers[i](
                label,
                out,
                skip_connection_input=skip_input,
                bu_value=bu_value,
            )
            z[i] = aux["z"]  # sampled variable at this layer (batch, ch, h, w)
            prior[i] = aux["prior"]
            posterior[i] = aux["posterior"]
            mu[i] = aux["mu"]


        # Final top-down layer
        out = self.final_top_down(out)
        data = {
            "z": z,  # list of tensors with shape (batch, ch[i], h[i], w[i])
            "prior": prior,
            "posterior": posterior,
            "mu": mu,
        }
        return out, data

    def _mask_input(self, x: torch.Tensor) -> torch.Tensor:
        """Fixed zero masking at the historical inpainting position."""
        x_masked = x.clone()
        b = (x.shape[-1] - self.mask_size) // 2
        e = b + self.mask_size
        x_masked[:, :, b:e, b:e] = 0.0
        return x_masked

    def _centre_crop(self, x: torch.Tensor) -> torch.Tensor:
        """Crop the centre window used for inpainting loss."""
        ps = x.shape[-1]
        ms = self.mask_size
        b = (ps - ms) // 2
        e = b + ms
        if self.conv_mult == 2:
            return x[:, :, b:e, b:e]
        else:
            return x[:, :, b:e, b:e, b:e]

    def pad_input(self, x, dim):
        """
        Pads input x so that its sizes are powers of 2
        :param x:
        :return: Padded tensor
        """
        size = self.get_padded_size(x.size(), dim)  # TODO check !
        x = pad_img_tensor(x, size)

        return x

    def get_padded_size(self, size, dim):
        """
        Returns the smallest size (H, W) of the image with actual size given
        as input, such that H and W are powers of 2.
        :param size: input size, tuple either (N, C, H, W) or (N, C, Z, H, W) or (H, W) or (Z, H, W)
        :return: 2-tuple (H, W)
        """
        # TODO check!!!
        # Overall downscale factor from input to top layer (power of 2)
        dwnsc = self.overall_downscale_factor
        # Make size argument into (heigth, width) or (depth, heigth, width)
        if len(size) in [2, 3, 4, 5]:
            size = size[-dim:]
        else:
            msg = (
                f"input size must be either (N, C, H, W) or (N, C, Z, H, W) or (H, W) or (Z, H, W), but it "
                f"has length {len(size)} (size={size})"
            )
            raise RuntimeError(msg)

        # Output smallest powers of 2 that are larger than current sizes
        padded_size = list(((s - 1) // dwnsc + 1) * dwnsc for s in size)
        return padded_size


    def get_top_prior_param_shape(self, dim, n_imgs=1):
        # TODO num channels depends on random variable we're using
        dwnsc = self.overall_downscale_factor
        sz = self.get_padded_size(self.input_array_shape, dim)
        c = self.z_dims[-1] * 2  # mu and logvar
        # For mixture model, we need parameters for each component
        c *= self.n_components
        if self.conv_mult == 2:
            h = sz[0] // dwnsc
            w = sz[1] // dwnsc
            top_layer_shape = (n_imgs, c, h, w)
        elif self.conv_mult == 3:
            z = sz[0] // dwnsc
            h = sz[1] // dwnsc
            w = sz[2] // dwnsc
            assert len(self.input_array_shape) >= 3, (
                "Depth dimension not specified for input array"
            )
            top_layer_shape = (n_imgs, c, z, h, w)
        else:
            raise AssertionError("Incorrect conv layer dimensions")
        return top_layer_shape

    def get_logits(self, features):
        """
        Get segmentation logits from the model given bottom-up values.

        Args:
            features: List of bottom-up feature (bu_values or mu) tensors from each layer.
        """
        feature_subset = []
        for i in range(len(features)):
            feature_subset.append(self.feature_selection_layers[i](features[i]))
        logits = self.segmentation_head(feature_subset)
        return logits, feature_subset

