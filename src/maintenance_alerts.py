
import math


def get_maintenance_alert(rul):

    rul = float(rul)

    if not math.isfinite(rul) or rul < 0:
        raise ValueError("RUL invalide")

    if rul < 20:
        return (
            "CRITIQUE",
            "Inspection prioritaire recommandee."
        )

    elif rul <= 50:
        return (
            "ATTENTION",
            "Planifier une inspection preventive."
        )

    else:
        return (
            "NORMAL",
            "Poursuivre la surveillance du moteur."
        )
