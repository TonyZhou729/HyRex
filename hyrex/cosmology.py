"""
Flat LCDM background for running HyRex as a standalone code.

``recomb_model`` takes pre-tabulated background quantities (a
``RecombInputs`` object) together with a parameter dictionary, which is how
a Boltzmann solver such as ABCMB drives it.  This module builds those inputs
from a handful of LCDM parameters.
"""

from jax import config
import jax.numpy as jnp

from .constants import c, hbar, G, TCMB_today, conv_factor, mH
from .hyrex import RecombInputs

config.update("jax_enable_x64", True)

def a(z):
    """
    Converts redshift to scale factor.

    Dimensions: None

    Parameters
    ----------
    z : float/jnp.array
        Requested redshift(s)

    Returns
    -------
    a : float/jnp.array
        Scale factor
    """
    return 1. / (1.+z)

def omega_rad0(Neff=3.044):
    """
    Calculates radiation density today.

    Dimensions: None

    Parameters
    ----------
    Neff : float
        Cosmological parameter, effective number of neutrino species

    Returns
    -------
    omega_rad0 : float
        The radiation density today.
    """
    # CMB photon energy density, in eV cm^{-3}
    rho_g0 = jnp.pi**2/15./hbar**3/c**3 * TCMB_today**4

    # Neutrino energy density today
    rho_nu0 = Neff*(7./8. * (4./11.)**(4./3.)) * rho_g0

    # Total radiation density
    rho_r0 = rho_g0 + rho_nu0

    # Divide by rho critical today to yield the dimensionless density param
    omega_rad0 = 8.*jnp.pi*G/3./conv_factor**2 * rho_r0

    return omega_rad0

def Hubble(z, h, omega_b, omega_cdm, omega_rad):
    """
    Computes the Hubble constant at given redshift and values of relevant cosmology parameters.

    Dimensions: s^{-1}

    WARNING: Assumes flatness (i.e. Om_m + Om_r + Om_Lambda = 1)

    Parameters
    ----------
    z : float/jnp.array
        Requested redshift(s)
    h : float
        Cosmological parameter, reduced Hubble parameter today defined as H0 / (100 km/s/Mpc)
    omega_b : float
        Cosmological parameter, baryon density fraction today.
    omega_cdm : float
        Cosmological parameter, cold dark matter density fraction today.
    omega_rad : float
        Cosmological parameter, radiation density fraction today.

    Returns
    -------
    H : float/jnp.array
        Hubble parameter at requested redshifts, in s^{-1}.
    """

    # Total matter density (same redshift for both)
    omega_m = omega_b + omega_cdm

    # Dark energy density
    omega_Lambda = h**2 - omega_m - omega_rad

    # Friedmann's equation
    H = conv_factor*jnp.sqrt(omega_rad/a(z)**4 + omega_m/a(z)**3 + omega_Lambda)

    return H

def nH(z, omega_b, YHe):
    """
    Computes the total hydrogen number density at redshift z.

    Dimensions: cm^{-3}

    Parameters
    ----------
    z : float/jnp.array
        Requested redshift(s).
    omega_b : float
        Cosmological parameter, baryon density fraction today.
    YHe : float
        Helium mass fraction.

    Returns
    -------
    nH : float
        Hydrogen number density at redshift z.
    """
    return (1-YHe) * 3 * omega_b * conv_factor**2 / 8 / jnp.pi / G / mH / a(z)**3

def TCMB(z):
    """
    Computes the CMB temperature at redshift z.

    Dimensions: eV

    Parameters
    ----------
    z : float/jnp.array
        Requested redshift(s).

    Returns
    -------
    TCMB : float/jnp.array
        CMB temperature.
    """
    return TCMB_today / a(z)

def recomb_args(RecModel, h, omega_b, omega_cdm, Neff, YHe):
    """
    Build the ``(recomb_inputs, params)`` argument of ``recomb_model``
    for a flat LCDM cosmology.

    Parameters
    ----------
    RecModel : hyrex.recomb_model
        Recombination model; its ``lna_axis_full`` sets the sampling grid.
    h : float
        Cosmological parameter, reduced Hubble parameter today defined as H0 / (100 km/s/Mpc)
    omega_b : float
        Cosmological parameter, baryon density fraction today.
    omega_cdm : float
        Cosmological parameter, cold dark matter density fraction today.
    Neff : float
        Cosmological parameter, effective number of neutrino species.
    YHe : float
        Helium mass fraction.

    Returns
    -------
    tuple
        (recomb_inputs, params), to be passed directly to ``RecModel``.
    """
    lna = RecModel.lna_axis_full
    z = jnp.exp(-lna) - 1.

    recomb_inputs = RecombInputs(
        lna_grid = lna,
        TCMB_arr = TCMB(z),
        nH_arr   = nH(z, omega_b, YHe),
        H_arr    = Hubble(z, h, omega_b, omega_cdm, omega_rad0(Neff)),
    )
    params = {
        'omega_b'  : jnp.asarray(omega_b, dtype=jnp.float64),
        'omega_cb' : jnp.asarray(omega_b + omega_cdm, dtype=jnp.float64),
        'Neff'     : jnp.asarray(Neff, dtype=jnp.float64),
        'YHe'      : jnp.asarray(YHe, dtype=jnp.float64),
    }
    return recomb_inputs, params
