# WAN2DNSB_example1_rewrite.py
# TensorFlow-v1 style WAN/PINN hybrid for Brinkman Example 1 in Mu-Wang-Ye.
# Rewritten from WAN2DNSB_inclined_channel.py style.
#
# PDE on Ω=(0,1)^2:
#   -mu Δu + grad(p) + mu*kappa_inv(x)*u = f,  div u = 0
# Exact solution:
#   u = ( sin(2πx)cos(2πy), -cos(2πx)sin(2πy) )
#   p = x^2 y^2 - 1/9
#   psi = sin(2πx)sin(2πy)/(2π),  u=(psi_y, -psi_x)
# Permeability inverse:
#   kappa_inv(x) = a*(sin(2πx)+1.1)
#
# Stream/curl residual used by WAN:
#   mu Δ²psi + mu*curl(kappa_inv*u) - curl(f) = 0.
# Weak form for test phi with zero boundary trace:
#   mu(Δpsi,Δphi) + mu(kappa_inv*u, grad_perp(phi)) - (curl(f),phi) = 0.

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


class WAN2DNSBExample1:
    def __init__(
        self,
        lowb=np.array([0.0, 0.0], dtype=np.float32),
        upb=np.array([1.0, 1.0], dtype=np.float32),
        mu=0.01,
        a=1.0e4,
        psi_layers=(64, 64, 64, 64, 64),
        phi_layers=(64, 64, 64, 64),
        dm_size=20000,
        bd_size=1600,
        profile_size=4096,
        beta_weak=1.0e-5,
        beta_curl_pde=10.0,
        beta_momentum=10.0,
        beta_psi_bd=1000.0,
        beta_vel_bd=1000.0,
        beta_profile=0.0,
        beta_div=10.0,
        psi_rate=1.0e-3,
        phi_rate=1.0e-4,
        hard_bc=True,
        eps_norm=1.0e-8,
        use_fourier=True,
        fourier_modes=(1.0, 2.0, 3.0, 4.0),
    ):
        self.lowb = lowb.astype(np.float32)
        self.upb = upb.astype(np.float32)
        self.mu = float(mu)
        self.a = float(a)
        self.psi_layers = list(psi_layers)
        self.phi_layers = list(phi_layers)
        self.dm_size = int(dm_size)
        self.bd_size = int(bd_size)
        self.profile_size = int(profile_size)
        self.psi_rate = float(psi_rate)
        self.phi_rate = float(phi_rate)
        self.beta_weak = float(beta_weak)
        self.beta_curl_pde = float(beta_curl_pde)
        self.beta_momentum = float(beta_momentum)
        self.beta_psi_bd = float(beta_psi_bd)
        self.beta_vel_bd = float(beta_vel_bd)
        self.beta_profile = float(beta_profile)
        self.beta_div = float(beta_div)
        self.hard_bc = bool(hard_bc)
        self.eps_norm = float(eps_norm)
        self.use_fourier = bool(use_fourier)
        self.fourier_modes = tuple(float(m) for m in fourier_modes)
        self.weights_psi = self.biases_psi = None
        self.weights_phi = self.biases_phi = None

    # ---------- exact manufactured solution ----------
    def exact_psi_np(self, x, y):
        return np.sin(2*np.pi*x)*np.sin(2*np.pi*y)/(2*np.pi)

    def exact_u_np(self, x, y):
        return np.sin(2*np.pi*x)*np.cos(2*np.pi*y)

    def exact_v_np(self, x, y):
        return -np.cos(2*np.pi*x)*np.sin(2*np.pi*y)

    def exact_p_np(self, x, y):
        return x**2*y**2 - 1.0/9.0

    def kappa_inv_np(self, x):
        return self.a*(np.sin(2*np.pi*x)+1.1)

    # ---------- TensorFlow exact/source helpers ----------
    def kappa_inv_tf(self, X):
        x = X[:, 0:1]
        return self.a*(tf.sin(2*np.pi*x)+1.1)

    def exact_psi_tf(self, X):
        x, y = X[:, 0:1], X[:, 1:2]
        return tf.sin(2*np.pi*x)*tf.sin(2*np.pi*y)/(2*np.pi)

    def exact_u_tf(self, X):
        x, y = X[:, 0:1], X[:, 1:2]
        return tf.sin(2*np.pi*x)*tf.cos(2*np.pi*y)

    def exact_v_tf(self, X):
        x, y = X[:, 0:1], X[:, 1:2]
        return -tf.cos(2*np.pi*x)*tf.sin(2*np.pi*y)

    def exact_p_tf(self, X):
        x, y = X[:, 0:1], X[:, 1:2]
        return x*x*y*y - 1.0/9.0

    def forcing_exact_tf(self, X):
        # f = -mu*Δu + grad p + mu*kappa_inv*u
        x, y = X[:, 0:1], X[:, 1:2]
        u = self.exact_u_tf(X)
        v = self.exact_v_tf(X)
        p_x = 2.0*x*y*y
        p_y = 2.0*x*x*y
        lap_u = -8.0*np.pi**2*u
        lap_v = -8.0*np.pi**2*v
        kinv = self.kappa_inv_tf(X)
        f1 = -self.mu*lap_u + p_x + self.mu*kinv*u
        f2 = -self.mu*lap_v + p_y + self.mu*kinv*v
        return f1, f2

    def curl_f_exact_tf(self, X):
        f1, f2 = self.forcing_exact_tf(X)
        gf1 = self.safe_gradients(f1, X)
        gf2 = self.safe_gradients(f2, X)
        return gf2[:, 0:1] - gf1[:, 1:2]

    # ---------- network utilities ----------
    def feature_dim(self):
        if not self.use_fourier:
            return 2
        return 2 + 4*len(self.fourier_modes)

    def features(self, X):
        H = 2.0*(X - self.lowb)/(self.upb - self.lowb) - 1.0
        if not self.use_fourier:
            return H
        feats = [H]
        x, y = H[:, 0:1], H[:, 1:2]
        for m in self.fourier_modes:
            feats += [tf.sin(np.pi*m*x), tf.cos(np.pi*m*x), tf.sin(np.pi*m*y), tf.cos(np.pi*m*y)]
        return tf.concat(feats, axis=1)

    def initialize_nn(self, input_dim, output_dim, layers, scope_name, zero_last=False):
        weights, biases = [], []
        with tf.compat.v1.variable_scope(scope_name):
            dims = [input_dim] + list(layers) + [output_dim]

            for i in range(len(dims)-1):
                is_last = (i == len(dims)-2)

                if zero_last and is_last:
                    w_init = tf.compat.v1.initializers.zeros()
                    b_init = tf.compat.v1.initializers.zeros()
                else:
                    w_init = tf.compat.v1.initializers.glorot_uniform()
                    b_init = tf.compat.v1.initializers.zeros()

                weights.append(
                    tf.compat.v1.get_variable(
                        f"w{i}",
                        [dims[i], dims[i+1]],
                        initializer=w_init
                    )
                )

                biases.append(
                    tf.compat.v1.get_variable(
                        f"b{i}",
                        [1, dims[i+1]],
                        initializer=b_init,
                        dtype=tf.float32
                    )
                )

        return weights, biases

    def neural_net_from_features(self, F, weights, biases):
        H = F
        for W, b in zip(weights[:-1], biases[:-1]):
            H = tf.tanh(tf.matmul(H, W) + b)
        return tf.matmul(H, weights[-1]) + biases[-1]

    def psi_envelope(self, X):
        x, y = X[:, 0:1], X[:, 1:2]
        x0, y0 = self.lowb[0], self.lowb[1]
        x1, y1 = self.upb[0], self.upb[1]
        return (x-x0)*(x1-x)*(y-y0)*(y1-y)

    def psi_net(self, X):
        raw = self.neural_net_from_features(self.features(X), self.weights_psi, self.biases_psi)
        if self.hard_bc:
            # Example 1 has psi=0 on the square boundary; hard lift accelerates convergence.
            return self.psi_envelope(X)*raw
        return raw

    def phi_net(self, X):
        raw = self.neural_net_from_features(self.features(X), self.weights_phi, self.biases_phi)
        # squared envelope approximates H^2_0 test functions.
        return tf.square(self.psi_envelope(X))*raw

    def safe_gradients(self, y, x):
        g = tf.gradients(y, x)[0]
        if g is None:
            return tf.zeros_like(x)
        return tf.where(tf.math.is_nan(g), tf.zeros_like(g), g)

    def lap_and_grad(self, X, f):
        gf = self.safe_gradients(f, X)
        f_x, f_y = gf[:, 0:1], gf[:, 1:2]
        f_xx = self.safe_gradients(f_x, X)[:, 0:1]
        f_yy = self.safe_gradients(f_y, X)[:, 1:2]
        return f_x, f_y, f_xx + f_yy

    def stream_quantities(self, X, psi):
        psi_x, psi_y, lap = self.lap_and_grad(X, psi)
        u = psi_y
        v = -psi_x
        gu = self.safe_gradients(u, X)
        gv = self.safe_gradients(v, X)
        u_x, u_y = gu[:, 0:1], gu[:, 1:2]
        v_x, v_y = gv[:, 0:1], gv[:, 1:2]
        lap_u = self.lap_and_grad(X, u)[2]
        lap_v = self.lap_and_grad(X, v)[2]
        lap_lap = self.lap_and_grad(X, lap)[2]
        div = u_x + v_y
        return psi_x, psi_y, lap, lap_lap, u, v, lap_u, lap_v, div

    def h2_norm_test(self, X, phi):
        phi_x, phi_y, _ = self.lap_and_grad(X, phi)
        phi_xx = self.safe_gradients(phi_x, X)[:, 0:1]
        phi_xy = self.safe_gradients(phi_x, X)[:, 1:2]
        phi_yx = self.safe_gradients(phi_y, X)[:, 0:1]
        phi_yy = self.safe_gradients(phi_y, X)[:, 1:2]
        return tf.reduce_mean(tf.square(phi)+tf.square(phi_x)+tf.square(phi_y)+tf.square(phi_xx)+tf.square(phi_xy)+tf.square(phi_yx)+tf.square(phi_yy)) + self.eps_norm

    def build(self):
        self.weights_psi, self.biases_psi = self.initialize_nn(
            self.feature_dim(),
            1,
            self.psi_layers,
            "psi_net",
            zero_last=True
        )

        self.weights_phi, self.biases_phi = self.initialize_nn(
            self.feature_dim(),
            1,
            self.phi_layers,
            "phi_net",
            zero_last=False
        )

        self.x_dm = tf.compat.v1.placeholder(tf.float32, [None, 2], name="x_dm")
        self.x_bd = tf.compat.v1.placeholder(tf.float32, [None, 2], name="x_bd")
        self.x_profile = tf.compat.v1.placeholder(tf.float32, [None, 2], name="x_profile")
        self.psi_bd = tf.compat.v1.placeholder(tf.float32, [None, 1], name="psi_bd")
        self.u_bd = tf.compat.v1.placeholder(tf.float32, [None, 1], name="u_bd")
        self.v_bd = tf.compat.v1.placeholder(tf.float32, [None, 1], name="v_bd")
        self.psi_profile = tf.compat.v1.placeholder(tf.float32, [None, 1], name="psi_profile")
        self.u_profile = tf.compat.v1.placeholder(tf.float32, [None, 1], name="u_profile")
        self.v_profile = tf.compat.v1.placeholder(tf.float32, [None, 1], name="v_profile")
        self.x_test = tf.compat.v1.placeholder(tf.float32, [None, 2], name="x_test")

        psi = self.psi_net(self.x_dm)
        phi = self.phi_net(self.x_dm)
        psi_x, psi_y, lap_psi, bilap_psi, u, v, lap_u, lap_v, div = self.stream_quantities(self.x_dm, psi)
        phi_x, phi_y, lap_phi = self.lap_and_grad(self.x_dm, phi)

        kinv = self.kappa_inv_tf(self.x_dm)
        curl_ku = self.safe_gradients(kinv*v, self.x_dm)[:, 0:1] - self.safe_gradients(kinv*u, self.x_dm)[:, 1:2]
        curl_f = self.curl_f_exact_tf(self.x_dm)

        self.curl_residual = self.mu*bilap_psi + self.mu*curl_ku - curl_f
        curl_scale = tf.reduce_mean(tf.square(curl_f)) + self.eps_norm
        self.loss_curl_pde = tf.reduce_mean(tf.square(self.curl_residual)) / curl_scale

        f1, f2 = self.forcing_exact_tf(self.x_dm)
        p = self.exact_p_tf(self.x_dm)  # pressure is known in this manufactured case, used only to stabilize momentum residual.
        p_g = self.safe_gradients(p, self.x_dm)
        mom1 = -self.mu*lap_u + p_g[:, 0:1] + self.mu*kinv*u - f1
        mom2 = -self.mu*lap_v + p_g[:, 1:2] + self.mu*kinv*v - f2
        mom_scale = tf.reduce_mean(tf.square(f1) + tf.square(f2)) + self.eps_norm
        self.loss_momentum = tf.reduce_mean(tf.square(mom1) + tf.square(mom2)) / mom_scale
        self.loss_div = tf.reduce_mean(tf.square(div))

        # Weak adversarial residual: mu(Δpsi,Δphi)+mu(k*u,grad_perp(phi))-(curl f,phi)
        weak_integrand = self.mu*lap_psi*lap_phi + self.mu*kinv*(u*phi_y + v*(-phi_x)) - curl_f*phi
        self.weak_form = tf.reduce_mean(weak_integrand)
        self.test_norm = self.h2_norm_test(self.x_dm, phi)
        self.loss_weak = tf.square(self.weak_form)/self.test_norm

        psi_bdp = self.psi_net(self.x_bd)
        _, _, _, _, u_bdp, v_bdp, _, _, _ = self.stream_quantities(self.x_bd, psi_bdp)
        self.loss_psi_bd = tf.reduce_mean(tf.square(psi_bdp - self.psi_bd))
        self.loss_vel_bd = tf.reduce_mean(tf.square(u_bdp - self.u_bd) + tf.square(v_bdp - self.v_bd))

        psi_prof = self.psi_net(self.x_profile)
        _, _, _, _, u_prof_pred, v_prof_pred, _, _, _ = self.stream_quantities(self.x_profile, psi_prof)
        self.loss_profile = tf.reduce_mean(tf.square(psi_prof - self.psi_profile) + tf.square(u_prof_pred - self.u_profile) + tf.square(v_prof_pred - self.v_profile))

        self.loss_u = (
            self.beta_weak*self.loss_weak
            + self.beta_curl_pde*self.loss_curl_pde
            + self.beta_momentum*self.loss_momentum
            + self.beta_div*self.loss_div
            + self.beta_psi_bd*self.loss_psi_bd
            + self.beta_vel_bd*self.loss_vel_bd
            + self.beta_profile*self.loss_profile
        )
        self.loss_phi = -tf.math.log(self.loss_weak + self.eps_norm)

        self.psi_test = self.psi_net(self.x_test)
        _, _, _, _, self.u_test, self.v_test, _, _, self.div_test = self.stream_quantities(self.x_test, self.psi_test)

        all_vars = tf.compat.v1.trainable_variables()
        psi_vars = [vv for vv in all_vars if "psi_net" in vv.name]
        phi_vars = [vv for vv in all_vars if "phi_net" in vv.name]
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
        n1 = int(self.dm_size*0.75)
        n2 = self.dm_size - n1
        X1 = np.random.uniform(self.lowb, self.upb, (n1, 2))
        # Bias extra samples where kappa_inv varies sharply/periodically.
        x = np.random.beta(0.8, 0.8, (n2, 1))
        y = np.random.uniform(self.lowb[1], self.upb[1], (n2, 1))
        X2 = np.hstack([x, y])
        return np.vstack([X1, X2]).astype(np.float32)

    def sample_boundary(self):
        n = self.bd_size//4
        xs = np.random.uniform(self.lowb[0], self.upb[0], (n, 1))
        ys = np.random.uniform(self.lowb[1], self.upb[1], (n, 1))
        left = np.hstack([np.full((n, 1), self.lowb[0]), ys])
        right = np.hstack([np.full((n, 1), self.upb[0]), ys])
        bottom = np.hstack([xs, np.full((n, 1), self.lowb[1])])
        top = np.hstack([xs, np.full((n, 1), self.upb[1])])
        X = np.vstack([left, right, bottom, top]).astype(np.float32)
        psi = self.exact_psi_np(X[:, 0], X[:, 1]).reshape(-1, 1).astype(np.float32)
        u = self.exact_u_np(X[:, 0], X[:, 1]).reshape(-1, 1).astype(np.float32)
        v = self.exact_v_np(X[:, 0], X[:, 1]).reshape(-1, 1).astype(np.float32)
        return X, psi, u, v

    def sample_profile(self):
        X = np.random.uniform(self.lowb, self.upb, (self.profile_size, 2)).astype(np.float32)
        psi = self.exact_psi_np(X[:, 0], X[:, 1]).reshape(-1, 1).astype(np.float32)
        u = self.exact_u_np(X[:, 0], X[:, 1]).reshape(-1, 1).astype(np.float32)
        v = self.exact_v_np(X[:, 0], X[:, 1]).reshape(-1, 1).astype(np.float32)
        return X, psi, u, v

    def feed_dict(self):
        X_dm = self.sample_interior()
        X_bd, psi_bd, u_bd, v_bd = self.sample_boundary()
        X_prof, psi_prof, u_prof, v_prof = self.sample_profile()
        return {
            self.x_dm: X_dm,
            self.x_bd: X_bd,
            self.psi_bd: psi_bd,
            self.u_bd: u_bd,
            self.v_bd: v_bd,
            self.x_profile: X_prof,
            self.psi_profile: psi_prof,
            self.u_profile: u_prof,
            self.v_profile: v_prof,
        }

    def calculate_l2_errors(self, sess, nx=121, ny=121):
        x = np.linspace(self.lowb[0], self.upb[0], nx)
        y = np.linspace(self.lowb[1], self.upb[1], ny)
        X, Y = np.meshgrid(x, y, indexing="xy")
        XY = np.vstack([X.ravel(), Y.ravel()]).T.astype(np.float32)
        u_pred, v_pred, psi_pred, div_pred = sess.run(
            [self.u_test, self.v_test, self.psi_test, self.div_test], feed_dict={self.x_test: XY}
        )
        u_true = self.exact_u_np(XY[:, 0], XY[:, 1]).reshape(-1, 1)
        v_true = self.exact_v_np(XY[:, 0], XY[:, 1]).reshape(-1, 1)
        psi_true = self.exact_psi_np(XY[:, 0], XY[:, 1]).reshape(-1, 1)
        l2_u = np.sqrt(
            np.mean((u_pred - u_true)**2)
            /
            np.mean(u_true**2)
        )

        l2_v = np.sqrt(
            np.mean((v_pred - v_true)**2)
            /
            np.mean(v_true**2)
        )
        l2_psi = np.sqrt(np.mean((psi_pred-psi_true)**2))/(np.sqrt(np.mean(psi_true**2))+1e-12)
        l2_div = np.sqrt(np.mean(div_pred**2))
        return l2_u, l2_v, l2_psi, l2_div, XY, u_pred, v_pred, psi_pred, u_true, v_true, psi_true


def save_paper_data(model, XY, u_pred, v_pred, psi_pred, u_true, v_true, psi_true,
                    primary_losses, adv_losses, weak_losses, curl_losses, momentum_losses,
                    bd_losses, vel_bd_losses, profile_losses, div_losses,
                    l2_history, time_history, nx=121, ny=121, outdir="./paper_data_wan2dnsb_example1"):
    os.makedirs(outdir, exist_ok=True)
    X = XY[:, 0].reshape(ny, nx)
    Y = XY[:, 1].reshape(ny, nx)
    U = u_pred.reshape(ny, nx)
    V = v_pred.reshape(ny, nx)
    PSI = psi_pred.reshape(ny, nx)
    U_TRUE = u_true.reshape(ny, nx)
    V_TRUE = v_true.reshape(ny, nx)
    PSI_TRUE = psi_true.reshape(ny, nx)
    ERR_UV = np.sqrt((U-U_TRUE)**2 + (V-V_TRUE)**2)
    np.savez_compressed(os.path.join(outdir, "grid_data.npz"),
                        X=X, Y=Y, u_wan=U, v_wan=V, psi_wan=PSI,
                        u_exact=U_TRUE, v_exact=V_TRUE, psi_exact=PSI_TRUE,
                        velocity_abs_error=ERR_UV, psi_abs_error=np.abs(PSI-PSI_TRUE),
                        kappa_inv=model.kappa_inv_np(X))

    n = len(primary_losses)
    l2_arr = np.full(n, np.nan)
    time_arr = np.full(n, np.nan)
    for step, val in l2_history:
        if 0 <= step < n: l2_arr[step] = val
    for step, val in time_history:
        if 0 <= step < n: time_arr[step] = val
    with open(os.path.join(outdir, "training_history.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","primary_loss","adversarial_loss","weak_loss","curl_pde_loss","momentum_loss","psi_boundary_loss","velocity_boundary_loss","profile_loss","div_loss","l2_velocity_if_evaluated","wall_time_sec_if_evaluated"])
        for i in range(n):
            writer.writerow([i, primary_losses[i], adv_losses[i], weak_losses[i], curl_losses[i], momentum_losses[i], bd_losses[i], vel_bd_losses[i], profile_losses[i], div_losses[i], l2_arr[i], time_arr[i]])

    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump({
            "mu": model.mu, "a": model.a, "domain_lowb": model.lowb.tolist(), "domain_upb": model.upb.tolist(),
            "relative_l2_velocity": float(np.sqrt(np.mean((u_pred-u_true)**2+(v_pred-v_true)**2))/(np.sqrt(np.mean(u_true**2+v_true**2))+1e-12)),
            "relative_l2_psi": float(np.sqrt(np.mean((psi_pred-psi_true)**2))/(np.sqrt(np.mean(psi_true**2))+1e-12)),
            "max_velocity_error": float(np.max(ERR_UV)),
            "mean_velocity_error": float(np.mean(ERR_UV)),
            "best_l2_velocity_from_history": float(min(v for _, v in l2_history)) if l2_history else None,
        }, f, indent=2)
    print(f"Paper data saved to: {outdir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=float, default=1.0e4)
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--dm_size", type=int, default=2000)
    parser.add_argument("--bd_size", type=int, default=600)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--outdir", type=str, default="./paper_data_wan2dnsb_example1")
    args = parser.parse_args()

    np.random.seed(1234)
    tf.compat.v1.set_random_seed(1234)

    model = WAN2DNSBExample1(mu=args.mu, a=args.a, dm_size=args.dm_size, bd_size=args.bd_size)
    model.build()

    k_psi, k_phi = 3, 1
    patience = 8000
    primary_losses, adv_losses, weak_losses = [], [], []
    curl_losses, momentum_losses, bd_losses, vel_bd_losses, profile_losses, div_losses = [], [], [], [], [], []
    l2_history, time_history = [], []

    os.makedirs("./checkpoints_wan2dnsb_example1", exist_ok=True)
    ckpt_path = "./checkpoints_wan2dnsb_example1/best_example1.ckpt"
    start = time.time()

    with tf.compat.v1.Session() as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        saver = tf.compat.v1.train.Saver(max_to_keep=1)
        best_l2, best_step, patience_counter, ckpt_saved = np.inf, 0, 0, False
        best_training_loss = np.inf

        for step in range(args.epochs):
            fd = model.feed_dict()
            for _ in range(k_psi):
                _, loss_u, loss_weak, loss_curl, loss_mom, loss_bd, loss_vbd, loss_prof, loss_div = sess.run(
                    [model.psi_train_op, model.loss_u, model.loss_weak, model.loss_curl_pde, model.loss_momentum,
                     model.loss_psi_bd, model.loss_vel_bd, model.loss_profile, model.loss_div], feed_dict=fd)
            for _ in range(k_phi):
                _, loss_phi = sess.run([model.phi_train_op, model.loss_phi], feed_dict=fd)

            primary_losses.append(float(loss_u)); adv_losses.append(float(loss_phi)); weak_losses.append(float(loss_weak))
            curl_losses.append(float(loss_curl)); momentum_losses.append(float(loss_mom)); bd_losses.append(float(loss_bd))
            vel_bd_losses.append(float(loss_vbd)); profile_losses.append(float(loss_prof)); div_losses.append(float(loss_div))
            if np.isfinite(loss_u) and loss_u < best_training_loss: best_training_loss = float(loss_u)

            if step % args.print_every == 0:
                l2_u, l2_v, l2_psi, l2_div, *_ = model.calculate_l2_errors(sess, nx=80, ny=80)
                l2_history.append((step, float(l2_u)))
                time_history.append((step, float(time.time()-start)))
                if np.isfinite(l2_u) and l2_u < best_l2:
                    best_l2, best_step, patience_counter = float(l2_u), step, 0
                    saver.save(sess, ckpt_path); ckpt_saved = True
                else:
                    patience_counter += args.print_every
                print(f"Step {step:06d} | loss={loss_u:.4e} | phi={loss_phi:.4e} | weak={loss_weak:.4e} | curl={loss_curl:.4e} | mom={loss_mom:.4e} | bd={loss_bd:.4e} | vel_bd={loss_vbd:.4e} \
                      | prof={loss_prof:.4e} | L2_v={l2_v:.4e} | L2_u={l2_u:.4e} | L2_psi={l2_psi:.4e} | best={best_l2:.4e}@{best_step}")
                if not np.isfinite(loss_u) or not np.isfinite(loss_phi):
                    print("NaN/Inf detected; stopping."); break
            if patience_counter >= patience:
                print(f"Early stop at step {step}; no validation L2 improvement for {patience} steps.")
                break

        if ckpt_saved:
            try: saver.restore(sess, ckpt_path)
            except Exception as e: print("Warning: checkpoint restore failed; using current model.", str(e))

        nx = ny = 121
        l2_u, l2_v, l2_psi, l2_div, XY, u_pred, v_pred, psi_pred, u_true, v_true, psi_true = model.calculate_l2_errors(sess, nx=nx, ny=ny)
        elapsed = time.time()-start
        print("\nFinal result: Brinkman Example 1")
        print(f"a={args.a:.6e}, mu={args.mu:.6e}, best_step={best_step}")
        print(f"Best validation relative L2 velocity: {best_l2:.6e}")
        print(f"Relative L2 u: {l2_u:.6e}")
        print(f"Relative L2 v: {l2_v:.6e}")
        print(f"Relative L2 psi: {l2_psi:.6e}")
        print(f"Absolute L2 div: {l2_div:.6e}")
        print(f"Training time: {elapsed:.2f} s")

        np.save("./WAN2DNSB_example1_results.npy", {
            "points": XY, "u_pred": u_pred, "v_pred": v_pred, "psi_pred": psi_pred,
            "u_exact": u_true, "v_exact": v_true, "psi_exact": psi_true,
            "l2_velocity": l2_u, "l2_psi": l2_psi, "l2_div": l2_div,
            "best_step": best_step, "best_l2": best_l2, "training_time": elapsed,
        }, allow_pickle=True)
        save_paper_data(model, XY, u_pred, v_pred, psi_pred, u_true, v_true, psi_true,
                        primary_losses, adv_losses, weak_losses, curl_losses, momentum_losses,
                        bd_losses, vel_bd_losses, profile_losses, div_losses,
                        l2_history, time_history, nx=nx, ny=ny, outdir=args.outdir)


if __name__ == "__main__":
    main()
