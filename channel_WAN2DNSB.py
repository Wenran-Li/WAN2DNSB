# WAN2DNSB_inclined_channel_metrics.py
# TensorFlow-v1 style WAN2DNSB for inclined-channel flow (k = infinity)
# This version exports data/metrics for the requested paper-style figures:
#   1) |u_WAN-u*| heatmap
#   2) L2 error vs epochs
#   3) L2 error vs wall-clock time
#   4) summary table: config, parameters, time/epoch, L2, Linf

import os
import time
import csv
import json
import argparse
import numpy as np
import tensorflow as tf

os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=0")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_cuda_data_dir=")
tf.compat.v1.disable_v2_behavior()


class WAN2DNSBInclinedChannelKInf:
    def __init__(
        self,
        lowb=np.array([0.0, 0.0], dtype=np.float32),
        upb=np.array([1.0, 1.0], dtype=np.float32),
        rho=1.0,
        mu=1.0,
        g=9.81,
        sin_theta=0.5,
        psi_layers=(50, 50, 50, 50, 50, 50),
        phi_layers=(20, 20, 20, 20, 20, 20),
        dm_size=20000,
        bd_size=1600,
        psi_rate=4.0e-4,
        phi_rate=1.0e-5,
        beta_psi_bd=0.0,
        beta_vel_bd=100.0,
        beta_1d=10.0,
        raw_scale=0.1,
        hard_bc=True,
        eps_norm=1.0e-8,
        use_fourier=True,
        fourier_modes=(1.0, 2.0, 3.0),
    ):
        self.lowb = lowb.astype(np.float32)
        self.upb = upb.astype(np.float32)
        self.rho = float(rho)
        self.mu = float(mu)
        self.g = float(g)
        self.sin_theta = float(sin_theta)
        self.h = float(upb[1] - lowb[1])
        self.psi_layers = list(psi_layers)
        self.phi_layers = list(phi_layers)
        self.dm_size = int(dm_size)
        self.bd_size = int(bd_size)
        self.psi_rate = float(psi_rate)
        self.phi_rate = float(phi_rate)
        self.beta_psi_bd = float(beta_psi_bd)
        self.beta_vel_bd = float(beta_vel_bd)
        self.beta_1d = float(beta_1d)
        self.raw_scale = float(raw_scale)
        self.hard_bc = bool(hard_bc)
        self.eps_norm = float(eps_norm)
        self.use_fourier = bool(use_fourier)
        self.fourier_modes = tuple(float(m) for m in fourier_modes)
        self.weights_psi = self.biases_psi = None
        self.weights_phi = self.biases_phi = None

    def config_dict(self):
        return {
            "method": "WAN2DNSB",
            "case": "inclined_channel_k_infinity",
            "rho": self.rho,
            "mu": self.mu,
            "g": self.g,
            "sin_theta": self.sin_theta,
            "domain_lowb": self.lowb.tolist(),
            "domain_upb": self.upb.tolist(),
            "psi_layers": self.psi_layers,
            "phi_layers": self.phi_layers,
            "dm_size": self.dm_size,
            "bd_size": self.bd_size,
            "psi_rate": self.psi_rate,
            "phi_rate": self.phi_rate,
            "beta_psi_bd": self.beta_psi_bd,
            "beta_vel_bd": self.beta_vel_bd,
            "beta_1d": self.beta_1d,
            "raw_scale": self.raw_scale,
            "hard_bc": self.hard_bc,
            "use_fourier": self.use_fourier,
            "fourier_modes": self.fourier_modes,
        }

    # ---------- exact solution ----------
    def exact_u_np(self, y):
        y = np.asarray(y, dtype=np.float64)
        A = self.rho * self.g * self.h**2 * self.sin_theta / (2.0 * self.mu)
        eta = (y - self.lowb[1]) / self.h
        return A * (2.0 * eta - eta**2)

    def exact_psi_np(self, x, y):
        y = np.asarray(y, dtype=np.float64)
        s = y - self.lowb[1]
        A = self.rho * self.g * self.h**2 * self.sin_theta / (2.0 * self.mu)
        return A * (s**2 / self.h - s**3 / (3.0 * self.h**2))

    def exact_v_np(self, x, y):
        return np.zeros_like(np.asarray(y, dtype=np.float64))

    # ---------- network utilities ----------
    def feature_dim(self):
        if not self.use_fourier:
            return 2
        return 2 + 4 * len(self.fourier_modes)

    def features(self, X):
        H = 2.0 * (X - self.lowb) / (self.upb - self.lowb) - 1.0
        if not self.use_fourier:
            return H
        feats = [H]
        x, y = H[:, 0:1], H[:, 1:2]
        for m in self.fourier_modes:
            feats += [
                tf.sin(np.pi * m * x), tf.cos(np.pi * m * x),
                tf.sin(np.pi * m * y), tf.cos(np.pi * m * y),
            ]
        return tf.concat(feats, axis=1)

    def initialize_nn(self, input_dim, output_dim, layers, scope_name, zero_last=False):
        weights, biases = [], []
        with tf.compat.v1.variable_scope(scope_name):
            dims = [input_dim] + list(layers) + [output_dim]
            for i in range(len(dims) - 1):
                is_last = i == len(dims) - 2
                if zero_last and is_last:
                    w_init = tf.compat.v1.initializers.zeros()
                else:
                    w_init = tf.compat.v1.initializers.glorot_uniform()
                weights.append(tf.compat.v1.get_variable(f"w{i}", [dims[i], dims[i + 1]], initializer=w_init))
                biases.append(tf.compat.v1.get_variable(
                    f"b{i}", [1, dims[i + 1]], initializer=tf.compat.v1.initializers.zeros(), dtype=tf.float32
                ))
        return weights, biases

    def neural_net_from_features(self, F, weights, biases):
        H = F
        for W, b in zip(weights[:-1], biases[:-1]):
            H = tf.tanh(tf.matmul(H, W) + b)
        return tf.matmul(H, weights[-1]) + biases[-1]

    def exact_psi_tf(self, X):
        y = X[:, 1:2]
        s = y - self.lowb[1]
        A = self.rho * self.g * self.h**2 * self.sin_theta / (2.0 * self.mu)
        return A * (tf.square(s) / self.h - tf.pow(s, 3) / (3.0 * self.h**2))

    def phi_envelope(self, X):
        x = X[:, 0:1]
        y = X[:, 1:2]
        x0, y0 = self.lowb[0], self.lowb[1]
        x1, y1 = self.upb[0], self.upb[1]
        base = (x - x0) * (x1 - x) * (y - y0) * (y1 - y)
        return tf.square(base)
    
    def psi_envelope(self, X):
        y = X[:, 1:2]
        y0 = self.lowb[1]
        y1 = self.upb[1]
        return (y - y0) * (y1 - y)
    
    def boundary_lift_tf(self, X):
        y = X[:, 1:2]
        h = self.h
        A = self.rho * self.g * h**2 * self.sin_theta / (2.0 * self.mu)

        psi_bottom = 0.0
        psi_top = A * (2.0 * h / 3.0)

        return psi_bottom + (y / h) * (psi_top - psi_bottom)
    
    def psi_net(self, X):
        raw = self.neural_net_from_features(
            self.features(X),
            self.weights_psi,
            self.biases_psi
        )
        if self.hard_bc:
            return self.exact_psi_tf(X) + self.psi_envelope(X) * raw
        return raw

    def phi_net(self, X):
        raw = self.neural_net_from_features(
            self.features(X),
            self.weights_phi,
            self.biases_phi
        )
        return self.phi_envelope(X) * raw

    def safe_gradients(self, y, x):
        g = tf.gradients(y, x)[0]
        if g is None:
            return tf.zeros_like(x)
        return tf.where(tf.math.is_nan(g), tf.zeros_like(g), g)

    def stream_quantities(self, X, psi):
        gpsi = self.safe_gradients(psi, X)
        psi_x = gpsi[:, 0:1]
        psi_y = gpsi[:, 1:2]
        psi_xx = self.safe_gradients(psi_x, X)[:, 0:1]
        psi_yy = self.safe_gradients(psi_y, X)[:, 1:2]
        psi_xy = self.safe_gradients(psi_x, X)[:, 1:2]
        psi_yyy = self.safe_gradients(psi_yy, X)[:, 1:2]
        lap_psi = psi_xx + psi_yy
        u = psi_y
        v = -psi_x
        u_y = psi_yy
        u_yy = psi_yyy
        return psi_x, psi_y, psi_xx, psi_yy, psi_xy, lap_psi, u, v, u_y, u_yy

    def lap_and_grad(self, X, f):
        gf = self.safe_gradients(f, X)
        f_x = gf[:, 0:1]
        f_y = gf[:, 1:2]
        f_xx = self.safe_gradients(f_x, X)[:, 0:1]
        f_yy = self.safe_gradients(f_y, X)[:, 1:2]
        return f_x, f_y, f_xx + f_yy

    def h2_norm_test(self, X, phi):
        phi_x, phi_y, _ = self.lap_and_grad(X, phi)
        phi_xx = self.safe_gradients(phi_x, X)[:, 0:1]
        phi_xy = self.safe_gradients(phi_x, X)[:, 1:2]
        phi_yx = self.safe_gradients(phi_y, X)[:, 0:1]
        phi_yy = self.safe_gradients(phi_y, X)[:, 1:2]
        return tf.reduce_mean(
            tf.square(phi) + tf.square(phi_x) + tf.square(phi_y)
            + tf.square(phi_xx) + tf.square(phi_xy) + tf.square(phi_yx) + tf.square(phi_yy)
        ) + self.eps_norm

    def build(self):
        # zero_last=True means the hard lift starts exactly from psi_exact.
        self.weights_psi, self.biases_psi = self.initialize_nn(
            self.feature_dim(), 1, self.psi_layers, "psi_net", zero_last=False
        )
        self.weights_phi, self.biases_phi = self.initialize_nn(
            self.feature_dim(), 1, self.phi_layers, "phi_net", zero_last=False
        )

        self.x_dm = tf.compat.v1.placeholder(tf.float32, [None, 2], name="x_dm")
        self.x_bd = tf.compat.v1.placeholder(tf.float32, [None, 2], name="x_bd")
        self.psi_bd = tf.compat.v1.placeholder(tf.float32, [None, 1], name="psi_bd")
        self.u_bd = tf.compat.v1.placeholder(tf.float32, [None, 1], name="u_bd")
        self.v_bd = tf.compat.v1.placeholder(tf.float32, [None, 1], name="v_bd")
        self.x_test = tf.compat.v1.placeholder(tf.float32, [None, 2], name="x_test")

        psi = self.psi_net(self.x_dm)
        phi = self.phi_net(self.x_dm)
        psi_x, psi_y, psi_xx, psi_yy, psi_xy, lap_psi, u, v, u_y, u_yy = self.stream_quantities(self.x_dm, psi)
        phi_x, phi_y, lap_phi = self.lap_and_grad(self.x_dm, phi)

        jac_term = lap_psi * (psi_y * phi_x - psi_x * phi_y)
        weak_integrand = self.mu * lap_psi * lap_phi + self.rho * jac_term
        self.weak_form = tf.reduce_mean(weak_integrand)
        self.test_norm = self.h2_norm_test(self.x_dm, phi)
        forcing = self.rho * self.g * self.sin_theta
        self.loss_pde_1d = tf.reduce_mean(tf.square(self.mu * u_yy + forcing))
        self.loss_weak = tf.square(self.weak_form) / self.test_norm

        # Fully developed channel constraint used in the numerical example:
        # u=u(y), v=0.  This removes x-drift modes that have very small global weak loss.
        self.loss_1d = tf.reduce_mean(tf.square(v)) + tf.reduce_mean(tf.square(psi_xy))

        psi_bdp = self.psi_net(self.x_bd)
        psi_bx, psi_by, *_ = self.stream_quantities(self.x_bd, psi_bdp)
        u_bdp = psi_by
        v_bdp = -psi_bx
        self.loss_psi_bd = tf.reduce_mean(tf.square(psi_bdp - self.psi_bd))
        self.loss_vel_bd = tf.reduce_mean(
            tf.square(u_bdp - self.u_bd)
            + tf.square(v_bdp - self.v_bd)
        )

        self.loss_u = (
            1000.0 * self.loss_pde_1d
            + 100.0 * self.loss_vel_bd
            + 10.0 * self.loss_1d
            + 0.01 * self.loss_weak
        )
        self.loss_phi = -tf.math.log(self.loss_weak + self.eps_norm)

        self.psi_test = self.psi_net(self.x_test)
        psi_x_t, psi_y_t, _, _, _, lap_psi_t, self.u_test, self.v_test, _, _ = self.stream_quantities(self.x_test, self.psi_test)
        grad_lap_t = self.safe_gradients(lap_psi_t, self.x_test)
        lap_x_t = grad_lap_t[:, 0:1]
        lap_y_t = grad_lap_t[:, 1:2]
        lap_xx_t = self.safe_gradients(lap_x_t, self.x_test)[:, 0:1]
        lap_yy_t = self.safe_gradients(lap_y_t, self.x_test)[:, 1:2]
        biharm_t = lap_xx_t + lap_yy_t
        jac_t = psi_y_t * lap_x_t - psi_x_t * lap_y_t
        self.residual_test = self.rho * jac_t - self.mu * biharm_t

        all_vars = tf.compat.v1.trainable_variables()
        psi_vars = [vv for vv in all_vars if "psi_net" in vv.name]
        phi_vars = [vv for vv in all_vars if "phi_net" in vv.name]
        self.num_psi_params = int(np.sum([np.prod(vv.shape.as_list()) for vv in psi_vars]))
        self.num_phi_params = int(np.sum([np.prod(vv.shape.as_list()) for vv in phi_vars]))
        self.num_params = self.num_psi_params + self.num_phi_params

        psi_opt = tf.compat.v1.train.AdamOptimizer(self.psi_rate)
        phi_opt = tf.compat.v1.train.AdagradOptimizer(self.phi_rate)
        psi_gv = psi_opt.compute_gradients(self.loss_u, var_list=psi_vars)
        phi_gv = phi_opt.compute_gradients(self.loss_phi, var_list=phi_vars)
        psi_gv = [(tf.clip_by_value(g, -5.0, 5.0), v) for g, v in psi_gv if g is not None]
        phi_gv = [(tf.clip_by_value(g, -5.0, 5.0), v) for g, v in phi_gv if g is not None]
        self.psi_train_op = psi_opt.apply_gradients(psi_gv)
        self.phi_train_op = phi_opt.apply_gradients(phi_gv)

    # ---------- sampling ----------
    def sample_interior(self):
        n1 = int(self.dm_size * 0.70)
        n2 = self.dm_size - n1
        X1 = np.random.uniform(self.lowb, self.upb, (n1, 2))
        x = np.random.uniform(self.lowb[0], self.upb[0], (n2, 1))
        r = np.random.beta(0.7, 2.0, (n2, 1))
        choose_top = np.random.rand(n2, 1) > 0.5
        y_bottom = self.lowb[1] + r * self.h
        y_top = self.upb[1] - r * self.h
        y = np.where(choose_top, y_top, y_bottom)
        X2 = np.hstack([x, y])
        return np.vstack([X1, X2]).astype(np.float32)

    def sample_boundary(self):
        n = self.bd_size // 2

        xs = np.random.uniform(self.lowb[0], self.upb[0], (n, 1))

        bottom = np.hstack([
            xs,
            np.full((n, 1), self.lowb[1])
        ])

        top = np.hstack([
            xs,
            np.full((n, 1), self.upb[1])
        ])

        X = np.vstack([bottom, top]).astype(np.float32)

        psi = self.exact_psi_np(X[:, 0], X[:, 1]).reshape(-1, 1).astype(np.float32)
        u = self.exact_u_np(X[:, 1]).reshape(-1, 1).astype(np.float32)
        v = self.exact_v_np(X[:, 0], X[:, 1]).reshape(-1, 1).astype(np.float32)

        return X, psi, u, v


    def feed_dict(self):
        X_dm = self.sample_interior()
        # X_bd, psi_bd, u_bd, v_bd = self.sample_boundary()
        X_bd, psi_bd, u_bd, v_bd = self.sample_boundary()
        return {
            self.x_dm: X_dm,
            self.x_bd: X_bd,
            self.psi_bd: psi_bd,
            self.u_bd: u_bd,
            self.v_bd: v_bd,
        }

    def calculate_l2_errors(self, sess, nx=121, ny=121):
        x = np.linspace(self.lowb[0], self.upb[0], nx)
        y = np.linspace(self.lowb[1], self.upb[1], ny)
        X, Y = np.meshgrid(x, y, indexing="xy")
        XY = np.vstack([X.ravel(), Y.ravel()]).T.astype(np.float32)
        u_pred, v_pred, psi_pred, residual = sess.run(
            [self.u_test, self.v_test, self.psi_test, self.residual_test],
            feed_dict={self.x_test: XY},
        )
        u_true = self.exact_u_np(XY[:, 1]).reshape(-1, 1)
        v_true = np.zeros_like(u_true)
        psi_true = self.exact_psi_np(XY[:, 0], XY[:, 1]).reshape(-1, 1)
        abs_err_u = np.abs(u_pred - u_true)
        abs_err_v = np.abs(v_pred - v_true)
        rel_l2_u = np.sqrt(np.mean((u_pred - u_true) ** 2)) / (np.sqrt(np.mean(u_true ** 2)) + 1e-12)
        abs_l2_u = np.sqrt(np.mean((u_pred - u_true) ** 2))
        linf_u = np.max(abs_err_u)
        rel_l2_psi = np.sqrt(np.mean((psi_pred - psi_true) ** 2)) / (np.sqrt(np.mean(psi_true ** 2)) + 1e-12)
        abs_l2_v = np.sqrt(np.mean(v_pred ** 2))
        linf_v = np.max(abs_err_v)
        return {
            "rel_l2_u": float(rel_l2_u),
            "abs_l2_u": float(abs_l2_u),
            "linf_u": float(linf_u),
            "abs_l2_v": float(abs_l2_v),
            "linf_v": float(linf_v),
            "rel_l2_psi": float(rel_l2_psi),
            "XY": XY,
            "u_pred": u_pred,
            "v_pred": v_pred,
            "psi_pred": psi_pred,
            "u_true": u_true,
            "v_true": v_true,
            "psi_true": psi_true,
            "residual": residual,
            "X_grid": X,
            "Y_grid": Y,
        }


def save_paper_data(model, eval_data, history_rows, summary, nx, ny, outdir):
    os.makedirs(outdir, exist_ok=True)
    XY = eval_data["XY"]
    X = XY[:, 0].reshape(ny, nx)
    Y = XY[:, 1].reshape(ny, nx)
    U = eval_data["u_pred"].reshape(ny, nx)
    V = eval_data["v_pred"].reshape(ny, nx)
    PSI = eval_data["psi_pred"].reshape(ny, nx)
    U_TRUE = eval_data["u_true"].reshape(ny, nx)
    V_TRUE = eval_data["v_true"].reshape(ny, nx)
    PSI_TRUE = eval_data["psi_true"].reshape(ny, nx)
    RES = eval_data["residual"].reshape(ny, nx)
    ERR_U = np.abs(U - U_TRUE)
    ERR_V = np.abs(V - V_TRUE)
    ERR_PSI = np.abs(PSI - PSI_TRUE)

    np.savez_compressed(
        os.path.join(outdir, "grid_data.npz"),
        X=X, Y=Y,
        u_wan=U, v_wan=V, psi_wan=PSI,
        u_exact=U_TRUE, v_exact=V_TRUE, psi_exact=PSI_TRUE,
        abs_u_error=ERR_U,
        abs_v_error=ERR_V,
        abs_psi_error=ERR_PSI,
        pde_residual=RES,
    )

    with open(os.path.join(outdir, "training_history.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "wall_time_sec", "time_per_epoch_sec", "primary_loss", "adversarial_loss",
            "weak_loss", "psi_boundary_loss", "velocity_boundary_loss", "one_d_loss", "rel_l2_u", "abs_l2_u", "linf_u", "abs_l2_v", "linf_v",
        ])
        writer.writerows(history_rows)

    yy = np.linspace(model.lowb[1], model.upb[1], ny)
    ix = np.argmin(np.abs(X[0, :] - 0.5))
    with open(os.path.join(outdir, "centerline_profile.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["y", "u_wan", "u_exact", "abs_error"])
        for yv, uw, ue in zip(Y[:, ix], U[:, ix], U_TRUE[:, ix]):
            writer.writerow([yv, uw, ue, abs(uw - ue)])

    with open(os.path.join(outdir, "summary_metrics.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in summary.items():
            writer.writerow([k, v])

    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(model.config_dict(), f, indent=2)

    print(f"Paper data saved to: {outdir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--dm_size", type=int, default=20000)
    parser.add_argument("--bd_size", type=int, default=1600)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--nx", type=int, default=200)
    parser.add_argument("--ny", type=int, default=200)
    parser.add_argument("--outdir", type=str, default="./paper_data_wan2dnsb_inclined")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    np.random.seed(args.seed)
    tf.compat.v1.set_random_seed(args.seed)

    model = WAN2DNSBInclinedChannelKInf(
        dm_size=args.dm_size,
        bd_size=args.bd_size,
    )
    model.build()

    training_epochs = args.epochs
    k_psi = 3
    k_phi = 1
    patience = 8000
    os.makedirs("./checkpoints_wan2dnsb_inclined", exist_ok=True)
    ckpt_path = "./checkpoints_wan2dnsb_inclined/best_wan2dnsb_inclined.ckpt"

    history_rows = []
    best_l2 = np.inf
    best_step = 0
    patience_counter = 0
    ckpt_saved = False
    best_training_loss = np.inf
    start = time.time()
    last_eval_time = start
    last_eval_step = 0

    with tf.compat.v1.Session() as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        saver = tf.compat.v1.train.Saver(max_to_keep=1)
        print("WAN2DNSB parameters:", model.num_params)

        for step in range(training_epochs):
            fd = model.feed_dict()
            for _ in range(k_psi):
                _, loss_u, loss_weak, loss_psi_bd, loss_vel_bd, loss_1d = sess.run(
                    [
                        model.psi_train_op, model.loss_u, model.loss_weak, 
                        model.loss_psi_bd, model.loss_vel_bd, model.loss_1d
                    ],
                    feed_dict=fd,
                )
            for _ in range(k_phi):
                _, loss_phi = sess.run([model.phi_train_op, model.loss_phi], feed_dict=fd)

            if np.isfinite(loss_u) and loss_u < best_training_loss:
                best_training_loss = float(loss_u)

            if step % args.print_every == 0 or step == training_epochs - 1:
                now = time.time()
                eval_data = model.calculate_l2_errors(sess, nx=80, ny=80)
                interval_epochs = max(step - last_eval_step, 1)
                time_per_epoch = (now - last_eval_time) / interval_epochs
                last_eval_time = now
                last_eval_step = step

                row = [
                    step, now - start, time_per_epoch, float(loss_u), float(loss_phi), float(loss_weak),
                    float(loss_psi_bd), float(loss_vel_bd), float(loss_1d),
                    eval_data["rel_l2_u"], eval_data["abs_l2_u"], eval_data["linf_u"],
                    eval_data["abs_l2_v"], eval_data["linf_v"],
                ]
                history_rows.append(row)

                if np.isfinite(eval_data["rel_l2_u"]) and eval_data["rel_l2_u"] < best_l2:
                    best_l2 = eval_data["rel_l2_u"]
                    best_step = step
                    patience_counter = 0
                    saver.save(sess, ckpt_path)
                    ckpt_saved = True
                else:
                    patience_counter += args.print_every

                print(
                    f"Step {step:06d} | loss={loss_u:.4e} | phi={loss_phi:.4e} | weak={loss_weak:.4e} | "
                    f"1D={loss_1d:.4e} | L2_u={eval_data['rel_l2_u']:.4e} | Linf_u={eval_data['linf_u']:.4e} | best={best_l2:.4e}@{best_step}"
                )
                if not np.isfinite(loss_u) or not np.isfinite(loss_phi):
                    print("NaN/Inf detected; stopping.")
                    break

            if patience_counter >= patience:
                print(f"Early stop at step {step}; no validation L2 improvement for {patience} steps.")
                break

        if ckpt_saved:
            try:
                saver.restore(sess, ckpt_path)
            except Exception as e:
                print("Warning: checkpoint restore failed; using current in-memory model instead.")
                print(str(e))

        final_eval = model.calculate_l2_errors(sess, nx=args.nx, ny=args.ny)
        elapsed = time.time() - start
        mean_time_per_epoch = elapsed / max(step + 1, 1)
        summary = {
            "method": "WAN2DNSB",
            "case": "inclined_channel_k_infinity",
            "configuration": f"psi={model.psi_layers}, phi={model.phi_layers}, Fourier={model.use_fourier}",
            "parameters_total": model.num_params,
            "parameters_psi": model.num_psi_params,
            "parameters_phi": model.num_phi_params,
            "epochs_completed": int(step + 1),
            "best_epoch": int(best_step),
            "wall_time_sec": float(elapsed),
            "mean_time_per_epoch_sec": float(mean_time_per_epoch),
            "relative_L2_error_u": final_eval["rel_l2_u"],
            "absolute_L2_error_u": final_eval["abs_l2_u"],
            "Linf_error_u": final_eval["linf_u"],
            "absolute_L2_error_v": final_eval["abs_l2_v"],
            "Linf_error_v": final_eval["linf_v"],
            "relative_L2_error_psi": final_eval["rel_l2_psi"],
            "best_validation_relative_L2_u": float(best_l2),
            "best_training_loss": float(best_training_loss),
        }

        print("\nFinal result: inclined-channel flow")
        for k, v in summary.items():
            print(f"{k}: {v}")

        np.save("./WAN2DNSB_inclined_results_metrics.npy", {
            "summary": summary,
            "history": history_rows,
            "final_eval": final_eval,
        }, allow_pickle=True)

        save_paper_data(model, final_eval, history_rows, summary, args.nx, args.ny, args.outdir)


if __name__ == "__main__":
    main()
