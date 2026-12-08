"""Per-box truffle shipping orders (按箱发运单) with whole/break packing decisions.

Public entry points::

    from truffle_fresh_recall.box_shipment import (
        BoxShipmentService, BoxShipmentRequest, BoxShipmentOrder, BoxUnit,
        LotRankRef, BoxPackingPolicy, plan_box_packing,
        LedgerChainIntegrityError, InventoryOverdraftError,
    )
"""

from .contracts import (
    BoxPackingMode,
    BoxPackingPolicy,
    BoxShipmentError,
    BoxShipmentRequest,
    BoxShipmentRequestError,
    BoxShipmentOrder,
    BoxUnit,
    ExcludedLot,
    InventoryOverdraftError,
    LedgerChainIntegrityError,
    LotRankRef,
    PackingPlan,
    PreBlockedLot,
    ShipmentBoxLine,
    ShipmentDecision,
    ShipmentFulfillment,
    ShipmentLotSummary,
    ShipmentReasonCode,
)
from .inventory import (
    BoxInventoryStore,
    BoxStock,
    InMemoryBoxInventoryStore,
    InventoryCommitReceipt,
    SqliteBoxInventoryStore,
    new_shipment_id,
)
from .packing import plan_box_packing
from .service import BoxShipmentService

# Natural aliases for callers that prefer "shipping"/"dispatch" wording.
BoxShippingService = BoxShipmentService
BoxShippingOrder = BoxShipmentOrder
BoxDispatchService = BoxShipmentService
ShippingService = BoxShipmentService
BoxOrderService = BoxShipmentService
ShippingOrder = BoxShipmentOrder
BoxOrder = BoxShipmentOrder
BoxDispatchOrder = BoxShipmentOrder

__all__ = [
    "BoxPackingMode",
    "BoxPackingPolicy",
    "BoxShipmentError",
    "BoxShipmentRequest",
    "BoxShipmentRequestError",
    "BoxShipmentOrder",
    "BoxShipmentService",
    "BoxShippingService",
    "BoxShippingOrder",
    "BoxDispatchService",
    "BoxDispatchOrder",
    "ShippingService",
    "BoxOrderService",
    "ShippingOrder",
    "BoxOrder",
    "BoxUnit",
    "BoxInventoryStore",
    "BoxStock",
    "ExcludedLot",
    "InMemoryBoxInventoryStore",
    "InventoryCommitReceipt",
    "InventoryOverdraftError",
    "LedgerChainIntegrityError",
    "LotRankRef",
    "PackingPlan",
    "PreBlockedLot",
    "ShipmentBoxLine",
    "ShipmentDecision",
    "ShipmentFulfillment",
    "ShipmentLotSummary",
    "ShipmentReasonCode",
    "SqliteBoxInventoryStore",
    "new_shipment_id",
    "plan_box_packing",
]
