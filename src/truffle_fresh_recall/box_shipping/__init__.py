"""Compatibility alias package for :mod:`truffle_fresh_recall.box_shipment`.

The canonical subsystem is ``box_shipment`` (按箱发运单).  This package is a
thin re-export so callers using the "box_shipping" naming can import the same
implementation, e.g.::

    from truffle_fresh_recall.box_shipping import BoxShippingService
    from truffle_fresh_recall.box_shipping.service import BoxShipmentService
"""

from ..box_shipment import *  # noqa: F401,F403
from ..box_shipment import (
    BoxShipmentOrder as BoxShippingOrder,
    BoxShipmentRequest as BoxShippingRequest,
    BoxShipmentService as BoxShippingService,
)

__all__ = [
    "BoxShippingService",
    "BoxShippingOrder",
    "BoxShippingRequest",
]
