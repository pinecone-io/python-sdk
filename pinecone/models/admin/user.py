"""User response models for the Admin API."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from msgspec import Struct

from pinecone.models._mixin import StructDictMixin, _struct_to_dict_recursive
from pinecone.models.admin.pagination import PaginationResponse


class UserAccount(StructDictMixin, Struct, kw_only=True):
    """One account a user can log in with.

    Attributes:
        type (str): The kind of account: ``"personal"`` for any login not tied to
            an SSO connection (email/code, Google, GitHub), or ``"sso"`` for an
            account on the organization's SSO connection. Other values may be
            added, so compare rather than assume the set is closed.
        name_id (str | None): The SAML NameID the identity provider sends for
            this account. Present only when ``type`` is ``"sso"``.

    Examples:
        >>> from pinecone.models.admin.user import UserAccount
        >>> account = UserAccount(type="sso", name_id="alice@example.com")
        >>> account.type, account.name_id
        ('sso', 'alice@example.com')
    """

    type: str
    name_id: str | None = None


class UserModel(StructDictMixin, Struct, kw_only=True):
    """Response model for a user who is a member of the organization.

    What the user is allowed to do is not part of this model. Permissions come
    only from role bindings, so read them through
    :meth:`RoleBindings.list() <pinecone.admin.role_bindings.RoleBindings.list>` with
    ``principal_type="user"`` and this ``id`` as ``principal_id``.

    Attributes:
        id (str): Unique identifier (UUID) for the user. This is the
            ``principal_id`` role-binding queries take, and it is not the ID of
            the invite the user accepted.
        email (str): The user's email address.
        name (str | None): The user's display name, or ``None`` when the user
            has not set one. The server omits the field entirely in that case.
        accounts (list[UserAccount] | None): The accounts the user can log in
            with: one ``"sso"`` :class:`UserAccount` per account on the
            organization's SSO connection, and one ``"personal"`` entry if the
            user has a personal account. ``None`` when the organization has no
            SSO connection, because the server then omits the field.

    Examples:
        >>> from pinecone.models.admin.user import UserAccount, UserModel
        >>> user = UserModel(id="e2e92523-85dc-4142-b8c2-e681be8b78df", email="alice@example.com")
        >>> user.email
        'alice@example.com'
        >>> user.name is None
        True

        In an organization with an SSO connection, ``accounts`` lists how the
        user can log in:

        >>> sso_user = UserModel(
        ...     id="e2e92523-85dc-4142-b8c2-e681be8b78df",
        ...     email="alice@example.com",
        ...     accounts=[
        ...         UserAccount(type="sso", name_id="alice@example.com"),
        ...         UserAccount(type="personal"),
        ...     ],
        ... )
        >>> [account.type for account in sso_user.accounts]
        ['sso', 'personal']

    .. seealso::
       - :class:`~pinecone.models.admin.invite.InviteModel`: the same person
         before they accepted, carrying a separate ID and a ``status``.
    """

    id: str
    email: str
    name: str | None = None
    accounts: list[UserAccount] | None = None


class UserList(Struct, kw_only=True):
    """A page of users, plus the cursor for the next page.

    One raw page of a user listing. Callers who reach users through
    :meth:`Users.list() <pinecone.admin.users.Users.list>` get a
    :class:`~pinecone.models.pagination.Paginator` instead, which follows these
    cursors for them.

    Attributes:
        data (list[UserModel]): The users on this page.
        pagination (PaginationResponse | None): Cursor envelope for the next
            page, or ``None`` on the final page.

    Examples:
        >>> from pinecone.models.admin.user import UserList, UserModel
        >>> users = UserList(
        ...     data=[
        ...         UserModel(
        ...             id="e2e92523-85dc-4142-b8c2-e681be8b78df",
        ...             email="alice@example.com",
        ...         )
        ...     ]
        ... )
        >>> len(users)
        1
        >>> users.has_more
        False
        >>> users.emails()
        ['alice@example.com']
    """

    data: list[UserModel] = []
    pagination: PaginationResponse | None = None

    def __iter__(self) -> Iterator[UserModel]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> UserModel:
        return self.data[index]

    @property
    def pagination_token(self) -> str | None:
        """Opaque cursor for the next page, or ``None`` if this is the last page."""
        return self.pagination.next if self.pagination is not None else None

    @property
    def has_more(self) -> bool:
        """``True`` when the server supplied a cursor for a further page."""
        return self.pagination_token is not None

    def emails(self) -> list[str]:
        """Return the email addresses on this page, in order."""
        return [user.email for user in self.data]

    def to_dict(self) -> dict[str, Any]:
        """Return this page as a serializable dict with ``data`` and ``pagination`` keys."""
        return {
            "data": [_struct_to_dict_recursive(user) for user in self.data],
            "pagination": _struct_to_dict_recursive(self.pagination),
        }

    def __repr__(self) -> str:
        summaries = ", ".join(f"<id={u.id!r}, email={u.email!r}>" for u in self.data)
        return f"UserList([{summaries}], has_more={self.has_more!r})"
