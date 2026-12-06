from accounts.rules import check_address


class Account:
    def __init__(self, name, email):
        self.name = name
        self.email = email if check_address(email) else None
