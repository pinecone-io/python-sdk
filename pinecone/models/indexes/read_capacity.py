"""How much read capacity an index has, and how it is provisioned.

``IndexModel.read_capacity`` is either on-demand or dedicated, told apart by
the ``mode`` key — see :data:`ReadCapacityResponse`. A ``mode`` this SDK does
not know reads as ``None``, so describing or listing such an index still works.

:class:`ReadCapacityParams` is the matching request shape, the
``read_capacity=`` argument of ``pc.indexes.create`` and
``pc.indexes.configure``.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from msgspec import Struct

__all__ = [
    "ReadCapacityAutoScaling",
    "ReadCapacityDedicatedConfig",
    "ReadCapacityDedicatedParams",
    "ReadCapacityDedicatedResponse",
    "ReadCapacityManualScaling",
    "ReadCapacityOnDemandResponse",
    "ReadCapacityParams",
    "ReadCapacityResponse",
    "ReadCapacityStatus",
    "ScalingConfigAuto",
    "ScalingConfigManual",
]


class ScalingConfigManual(Struct, kw_only=True):
    """The replica count you chose for dedicated read capacity.

    Present when ``scaling`` is ``"Manual"`` — you are sizing the read side
    yourself rather than letting Pinecone size it.

    Attributes:
        replicas: How many copies of each shard to run, which is what decides
            read throughput. ``0`` is legal and stops the index serving reads
            entirely — a way to pause the cost of an index you are not
            querying without deleting it.
        shards: **Deprecated.** Read
            :attr:`ReadCapacityDedicatedConfig.shards` instead. API version
            2026-10 moved the shard count out of ``manual``; the SDK copies
            ``dedicated.shards`` here so code written against 2026-07 keeps
            reading it. ``None`` when the server reports no shard count.
    """

    replicas: int
    shards: int | None = None


class ScalingConfigAuto(Struct, kw_only=True):
    """The replica bounds Pinecone autoscales an index between.

    Present when ``scaling`` is ``"Auto"``: Pinecone adds and removes
    replicas as read load changes, never going outside these bounds. Both
    are per shard. ``status.current_replicas`` reports where the autoscaler
    is now.

    Attributes:
        min_replicas: The fewest replicas per shard Pinecone scales down to.
            At least 1, so an autoscaled index can't pause; to pause one,
            switch it to ``"Manual"`` scaling with ``replicas`` set to 0.
        max_replicas: The most replicas per shard Pinecone scales up to.
            Read node limits count the index at ``shards × max_replicas``.
    """

    min_replicas: int
    max_replicas: int


class ReadCapacityStatus(Struct, kw_only=True):
    """Whether an index's read capacity is provisioned and serving.

    Separate from :class:`~pinecone.models.indexes.index.IndexStatus`: an
    index can be ready while its read tier is still scaling into place.

    Attributes:
        state: Where provisioning is — ``"Ready"`` most of the time,
            ``"Scaling"`` after a recent replica or shard change,
            ``"Migrating"`` while moving to a new node type, or
            ``"Error"``, in which case read ``error_message``. ``None`` if
            the server omits it.
        current_shards: Current number of active shards. ``None`` for an
            index with on-demand read capacity, which has no fixed shard
            count.
        current_replicas: Current number of active replicas per shard.
            For an autoscaled index this is where the autoscaler is now,
            and it changes without ``state`` leaving ``"Ready"``. ``None``
            for an index with on-demand read capacity, which has no fixed
            replica count.
        error_message: Message describing a read-capacity configuration
            issue; ``None`` unless ``state`` is ``"Error"``.
    """

    state: str | None = None
    current_shards: int | None = None
    current_replicas: int | None = None
    error_message: str | None = None


class ReadCapacityDedicatedConfig(Struct, kw_only=True):
    """What the dedicated read tier is made of.

    Attributes:
        node_type: Machine class the read tier runs on — ``"b1"``, or
            ``"t1"`` for more processing power and memory per node. Other
            values may appear and are passed through.
        scaling: How the replica count is decided: ``"Manual"`` or
            ``"Auto"``. Other values may appear and are passed through.
        shards: How many shards reads are split across, which is what
            decides how much data the read tier holds. ``status.current_shards``
            reports the live count. ``None`` if the server omits it.
        manual: The fixed replica count, as a :class:`ScalingConfigManual`.
            Present when ``scaling`` is ``"Manual"``.
        auto: The replica autoscaling bounds, as a
            :class:`ScalingConfigAuto`. Present when ``scaling`` is
            ``"Auto"``, in which case ``manual`` is ``None``.
    """

    node_type: str
    scaling: str
    shards: int | None = None
    manual: ScalingConfigManual | None = None
    auto: ScalingConfigAuto | None = None

    def __post_init__(self) -> None:
        if self.manual is None:
            return
        if self.shards is None:
            self.shards = self.manual.shards
        elif self.manual.shards is None:
            self.manual.shards = self.shards


class ReadCapacityOnDemandResponse(Struct, tag="OnDemand", tag_field="mode", kw_only=True):
    """Read capacity that scales with traffic and bills per read.

    The default, and the one with nothing to size: reads bill per operation,
    so there is no configuration to read back — only a status. Its ``mode`` is
    ``"OnDemand"``. Reach for :class:`ReadCapacityDedicatedResponse` when you
    want to control the shards and replicas serving reads instead; see
    `How Pinecone works <https://sdk.pinecone.io/python/guides/concepts.html>`__.

    Attributes:
        status: A :class:`ReadCapacityStatus`.
    """

    status: ReadCapacityStatus


class ReadCapacityDedicatedResponse(Struct, tag="Dedicated", tag_field="mode", kw_only=True):
    """Read capacity served by nodes provisioned for this index alone.

    Its ``mode`` is ``"Dedicated"``, and unlike on-demand it reports the
    hardware behind it, because you chose it. Changing the counts puts
    ``status.state`` into ``"Scaling"`` until the new shape is in place.

    Attributes:
        dedicated: A :class:`ReadCapacityDedicatedConfig` — node type and
            shard/replica counts.
        status: A :class:`ReadCapacityStatus`.
    """

    dedicated: ReadCapacityDedicatedConfig
    status: ReadCapacityStatus


#: The two read-capacity variants, told apart by their ``mode``. Narrow an
#: ``IndexModel.read_capacity`` with ``isinstance`` before reading
#: ``dedicated``, which only one variant has. A ``mode`` the SDK does not know
#: decodes ``IndexModel.read_capacity`` as ``None`` instead of failing.
ReadCapacityResponse = ReadCapacityOnDemandResponse | ReadCapacityDedicatedResponse


class ReadCapacityManualScaling(TypedDict):
    """The ``manual`` block of a :class:`ReadCapacityDedicatedParams`.

    A plain dict with one key; this :class:`~typing.TypedDict` only gives
    your editor and type checker the key name.

    Attributes:
        replicas (int): Replicas per shard. ``0`` pauses the index: it stops
            serving reads, and the read tier stops costing anything, until
            you raise it again.
    """

    replicas: int


class ReadCapacityAutoScaling(TypedDict):
    """The ``auto`` block of a :class:`ReadCapacityDedicatedParams`.

    A plain dict; this :class:`~typing.TypedDict` only gives your editor and
    type checker the key names. Both bounds are required every time, even on
    :meth:`~pinecone.client.indexes.Indexes.configure`: there is no changing
    one bound alone. The server rejects a ``min_replicas`` below 1 and a
    ``max_replicas`` below ``min_replicas``.

    Attributes:
        min_replicas (int): The fewest replicas per shard Pinecone scales
            down to.
        max_replicas (int): The most replicas per shard Pinecone scales up
            to.
    """

    min_replicas: int
    max_replicas: int


class ReadCapacityDedicatedParams(TypedDict, total=False):
    """The ``dedicated`` block of a :class:`ReadCapacityParams`.

    A plain dict; this :class:`~typing.TypedDict` only gives your editor and
    type checker the key names. Every key is optional to the type, but what
    the server requires depends on the call:

    - **Creating a dedicated index**, or moving an on-demand one to
      dedicated, needs ``node_type``, ``shards``, ``scaling``, and the block
      that matches ``scaling``.
    - **Changing a dedicated index** with
      :meth:`~pinecone.client.indexes.Indexes.configure` needs only what
      changes. A key you leave out keeps its current value, and changing
      only ``node_type`` or ``shards`` keeps the current scaling, ``Auto``
      bounds included.

    ``scaling`` and its block always go together: ``"Manual"`` with
    ``manual``, ``"Auto"`` with ``auto``. The server rejects either one sent
    alone, and a block that doesn't match ``scaling``. The SDK sends a
    ``manual`` block without ``scaling`` with ``"scaling": "Manual"``.

    Attributes:
        node_type (str): ``"b1"``, or ``"t1"`` for more processing power and
            memory per node.
        shards (int): How many shards to split the data across, at least 1.
            Autoscaling never changes it.
        scaling (str): ``"Manual"`` for a fixed replica count, or ``"Auto"``
            to have Pinecone move it between bounds. ``"Auto"`` needs an
            organization enabled for replica autoscaling; otherwise the
            SDK raises :exc:`~pinecone.errors.exceptions.ForbiddenError`.
        manual (ReadCapacityManualScaling): The replica count, with
            ``"Manual"``.
        auto (ReadCapacityAutoScaling): The replica bounds, with ``"Auto"``.
    """

    node_type: str
    shards: int
    scaling: Literal["Manual", "Auto"]
    manual: ReadCapacityManualScaling
    auto: ReadCapacityAutoScaling


class _ReadCapacityParamsRequired(TypedDict):
    """Required fields of :class:`ReadCapacityParams`."""

    mode: Literal["OnDemand", "Dedicated"]


class ReadCapacityParams(_ReadCapacityParamsRequired, total=False):
    """The ``read_capacity=`` argument of ``create`` and ``configure``, typed.

    A plain dict; this :class:`~typing.TypedDict` only gives your editor and
    type checker the key names, and a dict with the same keys works
    everywhere this does. ``{"mode": "OnDemand"}`` asks for read capacity
    that scales with traffic and bills per read. ``"Dedicated"`` asks for
    read nodes provisioned for the index alone, configured by ``dedicated``.

    An index with dedicated read capacity can't go back to on-demand; the
    server rejects that with a 400.

    Attributes:
        mode (str): ``"OnDemand"`` or ``"Dedicated"``.
        dedicated (ReadCapacityDedicatedParams): The dedicated read tier, with
            ``"Dedicated"``.

    Examples:
        Dedicated read capacity on one shard, with Pinecone moving the
        replica count between 1 and 3 as load changes:

        .. code-block:: python

            from pinecone import Pinecone, ReadCapacityParams

            pc = Pinecone()
            read_capacity: ReadCapacityParams = {
                "mode": "Dedicated",
                "dedicated": {
                    "node_type": "b1",
                    "shards": 1,
                    "scaling": "Auto",
                    "auto": {"min_replicas": 1, "max_replicas": 3},
                },
            }
            pc.indexes.create(
                name="support-tickets",
                schema={
                    "fields": {
                        "embedding": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}
                    }
                },
                read_capacity=read_capacity,
            )

        Raising the ceiling later. Both bounds go in every time, and
        ``node_type`` and ``shards`` keep their values:

        .. code-block:: python

            pc.indexes.configure(
                "support-tickets",
                read_capacity={
                    "mode": "Dedicated",
                    "dedicated": {
                        "scaling": "Auto",
                        "auto": {"min_replicas": 1, "max_replicas": 6},
                    },
                },
            )

        Switching back to a fixed count turns autoscaling off:

        .. code-block:: python

            pc.indexes.configure(
                "support-tickets",
                read_capacity={
                    "mode": "Dedicated",
                    "dedicated": {"scaling": "Manual", "manual": {"replicas": 2}},
                },
            )
    """

    dedicated: ReadCapacityDedicatedParams
