import numpy as np

def scaled_invariant_mass(data, epsilon):

    vectors = []

    for i in [1, 2]:

        pt = data[
            f"mu{i}_pt"
        ].to_numpy(dtype=np.float64)

        eta = data[
            f"mu{i}_eta"
        ].to_numpy(dtype=np.float64)

        phi = data[
            f"mu{i}_phi"
        ].to_numpy(dtype=np.float64)

        mass = data[
            f"mu{i}_mass"
        ].to_numpy(dtype=np.float64)

        pt = pt * (1 + epsilon)

        px = pt * np.cos(phi)
        py = pt * np.sin(phi)
        pz = pt * np.sinh(eta)

        energy = np.sqrt(
            px**2 + py**2 + pz**2 + mass**2
        )

        vectors.append(
            (energy, px, py, pz)
        )

    E1, px1, py1, pz1 = vectors[0]
    E2, px2, py2, pz2 = vectors[1]

    mass_squared = (
        (E1 + E2)**2
        - (px1 + px2)**2
        - (py1 + py2)**2
        - (pz1 + pz2)**2
    )

    if np.any(mass_squared < -1e-8):
        raise ValueError(
            "Unphysical negative mass squared"
        )

    return np.sqrt(
        np.maximum(mass_squared, 0)
    )
