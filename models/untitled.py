import torch
import torch.nn as nn


class Model(nn.Module):
    """
    PI-DLinear model (architecture side).

    This is a simple DLinear-style model:
      - Applies a linear mapping along the time dimension, shared across channels.

    Physics-informed behaviour (PI) is added at the *training* level via an
    extra loss term (e.g., in Exp_Long_Term_Forecast), not inside this class.
    """
    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.task_name = configs.task_name

        # number of input channels (multivariate)
        self.channels = configs.enc_in

        # Linear mapping from seq_len -> pred_len, shared across channels.
        # We apply it along the time dimension.
        self.linear = nn.Linear(self.seq_len, self.pred_len)

        # Optional projection for classification task (if ever used)
        if self.task_name == 'classification':
            self.projection = nn.Linear(
                configs.enc_in * configs.seq_len,
                configs.num_class
            )

    # -------------------------
    # Core forecasting logic
    # -------------------------
    def forecast(self, x_enc):
        """
        x_enc: [B, L, C]
        returns: [B, H, C]  (H = pred_len)
        """
        # Move time dimension last -> [B, C, L]
        x = x_enc.permute(0, 2, 1)
        # Apply the same Linear to each channel's time-series
        y = self.linear(x)              # [B, C, H]
        # Back to [B, H, C]
        y = y.permute(0, 2, 1)
        return y

    # -------------------------
    # Optional stubs for other tasks
    # -------------------------
    def imputation(self, x_enc):
        # For imputation you could reuse forecast, or implement your own.
        return self.forecast(x_enc)

    def anomaly_detection(self, x_enc):
        # For anomaly detection, again you may reuse forecast as a baseline.
        return self.forecast(x_enc)

    def classification(self, x_enc):
        # Simple classification head on top of encoder output.
        enc_out = self.forecast(x_enc)              # [B, H, C]
        output = enc_out.reshape(enc_out.shape[0], -1)  # [B, H*C]
        output = self.projection(output)                # [B, num_classes]
        return output

    # -------------------------
    # Forward dispatcher
    # -------------------------
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """
        Matches the interface used by exp_long_term_forecasting.py:
            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, dbg_mask)
        Only x_enc is actually used here.
        """
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            # exp_long_term_forecasting will still slice outputs[:, -pred_len:, :]
            return self.forecast(x_enc)

        if self.task_name == 'imputation':
            return self.imputation(x_enc)

        if self.task_name == 'anomaly_detection':
            return self.anomaly_detection(x_enc)

        if self.task_name == 'classification':
            return self.classification(x_enc)

        # Fallback: behave like forecasting
        return self.forecast(x_enc)
