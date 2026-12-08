"""Compatibility alias package for :mod:`truffle_fresh_recall.box_shipment`.

The canonical implementation lives in ``box_shipment`` (按箱发运单).  This
package re-exports it under the repository's ``dispatch`` vocabulary::

    from truffle_fresh_recall.box_dispatch import BoxDispatchService
    from truffle_fresh_recall.box_dispatch.service import BoxShipmentService
"""

from ..box_shipment import *  # noqa: F401,F403
from ..box_shipment import BoxShipmentService as BoxDispatchService

__all__ = ["BoxDispatchService"]
