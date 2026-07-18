import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit
from scipy.special import gamma

# -------------------------
# Load observed spectrum
# -------------------------

data = np.loadtxt("HD146233_Hbeta_normalized.txt")

wave = data[:,0]
flux = data[:,1]
sigma = data[:,2]

# -------------------------
# Sersic profile
# -------------------------

def sersic(lam, A, lam0, b, n):
    return 1.0 - A*np.exp(-np.abs((lam-lam0)/b)**n)

# -------------------------
# Initial guesses
# -------------------------

p0 = [
    0.45,
    4861.33,
    3.5,
    2.0
]

bounds = (
    [0.0,4859,0.2,0.5],
    [1.0,4863,20.0,10.0]
)

# -------------------------
# Fit
# -------------------------

popt, pcov = curve_fit(
    sersic,
    wave,
    flux,
    sigma=sigma,
    absolute_sigma=True,
    p0=p0,
    bounds=bounds,
    maxfev=20000
)

perr = np.sqrt(np.diag(pcov))

A,lam0,b,n = popt

print()

print("Best-fit parameters")

print("-------------------")

print(f"A      = {A:.5f} +/- {perr[0]:.5f}")

print(f"lambda = {lam0:.5f} +/- {perr[1]:.5f}")

print(f"b      = {b:.5f} +/- {perr[2]:.5f}")

print(f"n      = {n:.5f} +/- {perr[3]:.5f}")

# -------------------------
# Reduced chi2
# -------------------------

model = sersic(wave,*popt)

chi2 = np.sum(((flux-model)/sigma)**2)

dof = len(wave)-4

redchi = chi2/dof

print()

print(f"Reduced chi2 = {redchi:.3f}")

# -------------------------
# Equivalent width
# -------------------------

EW_numeric = np.trapz(1-flux,wave)

EW_analytic = 2*A*b*gamma(1+1/n)

print()

print(f"EW numerical = {EW_numeric:.4f} A")

print(f"EW analytic  = {EW_analytic:.4f} A")

# -------------------------
# Plot
# -------------------------

fig,(ax1,ax2)=plt.subplots(
    2,
    1,
    figsize=(9,7),
    sharex=True,
    gridspec_kw={"height_ratios":[3,1]}
)

ax1.plot(wave,flux,label="Observed")
ax1.plot(wave,model,"r",lw=2,label="Sersic fit")

ax1.set_ylabel("Normalized Flux")

ax1.legend()

residual=flux-model

ax2.plot(wave,residual,color="black")

ax2.axhline(0,color="red",ls="--")

ax2.set_ylabel("Residual")

ax2.set_xlabel("Wavelength (A)")

plt.tight_layout()

plt.savefig("Q5_observed_sersic_fit.png",dpi=300)

print()

print("Saved figure: Q5_observed_sersic_fit.png")
