from accounts.models import Account


def signup(form):
    return Account(form["name"], form.get("email", ""))
