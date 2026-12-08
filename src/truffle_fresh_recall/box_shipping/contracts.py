"""Re-export of :mod:`truffle_fresh_recall.box_shipment.contracts` under box_shipping."""

from ..box_shipment.contracts import *  # noqa: F401,F403
from ..box_shipment.contracts import (
    BoxShipmentOrder as BoxShippingOrder,
    BoxShipmentRequest as BoxShippingRequest,
)

__all__ = ["BoxShippingOrder", "BoxShippingRequest"]
