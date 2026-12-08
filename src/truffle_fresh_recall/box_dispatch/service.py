"""Re-export of :mod:`truffle_fresh_recall.box_shipment.service` under box_dispatch."""

from ..box_shipment.service import BoxShipmentService as BoxDispatchService
from ..box_shipment.service import BoxShipmentService

__all__ = ["BoxShipmentService", "BoxDispatchService"]
