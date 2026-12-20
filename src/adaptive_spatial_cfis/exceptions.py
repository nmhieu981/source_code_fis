class UnresolvedSpecificationError(RuntimeError):
    """A scientific dependency has no unambiguous, implemented source policy."""

    def __init__(self, component, ambiguity_ids):
        self.component = component
        self.ambiguity_ids = tuple(ambiguity_ids)
        super().__init__(f"{component}: unresolved specification [{', '.join(self.ambiguity_ids)}]. See docs/ambiguity_register.md")
