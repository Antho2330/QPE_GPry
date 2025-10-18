from gpry.run import Runner
from gpry.kernels import Matern
from gpry.acquisition_functions import LogExp
from gpry.preprocessing import Normalize_bounds
from gpry.gp_acquisition import BatchOptimizer
from gpry.gpr import GaussianProcessRegressor

import numpy as np
import matplotlib.pyplot as plt
from astropy.constants import G, c, M_sun,h, k_B, sigma_sb
from astropy import units as u
from einsteinpy.geodesic import Timelike
from tqdm import tqdm
from gpt import bl_to_cartesian
from scipy.interpolate import interp1d
import os
import pandas as pd




def model(ecc, M_bh_val, M_star, incl, phase, sigma, H_R, eta, t_obs):
    M_bh_val=M_bh_val*1e6
    sigma = sigma* 100 * u.kg / (u.m) ** 2
    spin = 0.5
    steps = 900
    incl=incl* np.pi
    m_star_val= M_star * 5
    phase= phase * np.pi
    # Constants & Setup
    m_star = m_star_val * M_sun

    R_star = (m_star.value) ** 0.8 * u.m

    M_bh = M_bh_val * M_sun

    r_g = G * M_bh / c**2

    t_g = G * M_bh / c**3
    period_0 = 22000 * u.s


    # === Derived Quantities ===
    A = np.pi * R_star**2

    a_geom = ((period_0 / (2 * np.pi))**2 * G * M_bh) ** (1 / 3) / r_g

    r0 = a_geom * (1 + ecc)

    theta0 = incl
    phi0 = phase
    pr0 = pth0 = 0
    v_phi = np.sqrt((1 - ecc) / (a_geom * (1 + ecc)))
    pph0 = r0 * np.sin(theta0) * v_phi


    position = [r0, theta0, phi0]
    momentum = [pr0, pth0, pph0]
    t_o = 0.0

    flare_events = []


    rs_full, ths_full, phis_full = [], [], []


    for _ in tqdm(range(steps)):
        geod = Timelike(
            metric="Kerr", metric_params=(spin,),
            position=position, momentum=momentum,
            time=t_o, steps=25, delta=0.2,
            omega=0.1, suppress_warnings=True,
            return_cartesian=False
        )
        _, data = geod.trajectory
        rs, ths, phis = data[:, 1], data[:, 2], data[:, 3]
        prs, pths, pphs = data[:, 5], data[:, 6], data[:, 7]
        times_geom = data[:, 0] + t_o
        t_o = times_geom[-1]

        r_o, th_o, phi_o = rs[-1], ths[-1], phis[-1]
        pr_o, pth_o, pph_o = prs[-1], pths[-1], pphs[-1]


        if r_o < 5:
            break

        x, _, z_vals = bl_to_cartesian(rs, ths, phis, spin)

        crossed = any(z_vals[i] *z_vals[i + 1] < 0 for i in range(len(z_vals) - 1))
        #print(z_vals)


        if crossed:

            print(z_vals)

            H = r_o * H_R * r_g
            M_pert = sigma * A  # in kg
            speed = (c / np.sqrt(np.abs(rs)))
            v_star = speed[-1]  # total velocity



            # Shock flare
            E_shock = 0.5 * M_pert * v_star**2

            t_cross = 2 * H / np.abs(v_star)

            print((f"t_cross ={t_cross:.2f} "))

            L_shock = eta* (E_shock / t_cross).to(u.erg / u.s)





            # Save flare events: (peak time, energy, duration)
            flare_events.append((t_o * t_g, L_shock, t_cross))



        rs_full.extend(rs)
        ths_full.extend(ths)
        phis_full.extend(phis)
        position = [r_o, th_o, phi_o]
        momentum = [pr_o, pth_o, pph_o]


    t_lightcurve = np.linspace(0, (t_o * t_g).value * 1.1, 2000) * u.s
    luminosity = np.zeros_like(t_lightcurve.value) * u.erg / (u.s)

    for t0, L_peak, dt in flare_events:
        sigma_t = (dt / 2.355).value

        flare = (L_peak / (sigma_t * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((t_lightcurve - t0).value / sigma_t)**2)

        luminosity += flare



    luminosity += 2.5e41 * u.erg /u.s # in erg/s




    f = interp1d(
    t_lightcurve.to_value(u.s),
    luminosity.to_value(u.erg / u.s),
    bounds_error=False,
    fill_value=(
        luminosity[0].to_value(u.erg / u.s),     # for t < min
        luminosity[-1].to_value(u.erg / u.s)     # for t > max
    )
)

    plt.figure(figsize=(8, 5))
    plt.plot(t_lightcurve.to(u.s).value, luminosity.to(u.erg/u.s).value, color='blue', lw=1.5)
    plt.xlabel("Time [s]")
    plt.ylabel("Luminosity [erg/s]")
    plt.title(f"Lightcurve (ecc = {ecc:.2f})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"/Users/anthonyasselin/Desktop/Test_Plots/2d_e_mbh/light_curves/lightcurve(ecc,M_bh)_({ecc:.2f},{M_bh:.2f}).png", dpi=300)
    plt.close()

    x_full, y_full, z_full = bl_to_cartesian(np.array(rs_full), np.array(ths_full), np.array(phis_full), spin)

    return f(t_obs)

true_ecc = 0.1
true_mbh= 0.5
true_m_star = 1
true_incl = 1/4
true_phase = 1
true_sigma = 1
true_H_R = 0.3
true_eta = 0.3


###Fiducial lightcurve
t_obs = np.linspace(0, 1e5, 10000)
lum_true = model(true_ecc, true_mbh,true_m_star,true_incl ,true_phase ,true_sigma ,true_H_R ,true_eta , t_obs)


#lum_err = max(0.1 * np.nanmax(lum_true), 1e-12) ##No error for now

lum_obs = lum_true.copy()


##Bounds

bounds = np.array([[0.08, 0.14],[0.3,0.6],[0.5,1.5],[1/6,1/3],[1/2,3/2],[0.5,1.5],[0.1,0.5],[0.1,0.5]])

norm = Normalize_bounds(bounds)
print(norm)
bounds= norm.transform_bounds(bounds)###
print(bounds)

plot_dir = gp_dir




evaluated_points = []

def log_likelihood(params_array):


    params_array = np.atleast_2d(params_array).astype(float)
    loglikes = np.empty(params_array.shape[0], dtype=float)

    for i, (ecc, M_bh_val, M_star, incl, phase, sigma, H_R, eta) in enumerate(params_array):
        model_p = model(ecc, M_bh_val, M_star, incl, phase, sigma, H_R, eta, t_obs)
        if not np.all(np.isfinite(model_p)):
            loglikes[i] = -np.inf
            continue
        chi2 = np.sum(((lum_obs - model_p) / lum_err) ** 2)
        loglike = -0.5 * chi2
        loglikes[i] = loglike
        print(f"ecc={ecc:.4f}, M_bh={M_bh_val:.2e},M_star={M_star:.4f}, incl={incl:.2e},phase={phase:.4f}, sigma={sigma:.2e},H_R={H_R:.4f}, eta={eta:.2e} → loglike={loglike:.4f}")
        evaluated_points.append((ecc, M_bh_val, loglike))

    return loglikes

options = {
    "max_initial": 100,
    "max_total": 100,
    "n_initial": 25,  ### Set that of some multiple of dim
    "n_points_per_acq": 2
}

#X_train = np.linspace(0.08, 0.14, 3)[:, None]
#y_train = log_likelihood(X_train).ravel()

# Define kernel   ##Make a constant kernel vary instead 1.0
kernel = 1.0 * Matern(length_scale=0.05,
                      length_scale_bounds=(1e-3, 1),  ###check bounds
                      nu=1.5)  ### Look at 5/2



acq = LogExp(dimension=8) ###

gp_acq = BatchOptimizer(bounds=bounds, acq_func=acq, preprocessing_X=norm) ###

###

checkpoint = "output/advanced"
runner = Runner(
    loglike=log_likelihood,
    gp_acquisition= gp_acq,
    bounds=bounds,
    options=options,
    gpr = {'kernel': kernel, 'n_restarts_optimizer': 5,'account_for_inf':None},
    initial_proposer='uniform',
    checkpoint=checkpoint,    ### Output/advanced folder
    load_checkpoint="overwrite",
    verbose=4,
    plots=True,   ### Add corner
)

###python script.py 2>&1 | tee output.log

runner.run()




runner.generate_mc_sample(sampler={'nested': {'Rminus1_stop': 0.01, 'max_tries': 1000}})
runner.plot_mc(output=os.path.join("/Users/anthonyasselin/Desktop/Test_Plots/Full", "corner.png"))
mc_samples_dict = runner.last_mc_samples()
print(mc_samples_dict)
