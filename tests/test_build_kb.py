import pytest

from scripts.build_kb import html_to_text, in_scope


def test_headings_and_steps_survive():
    html = (
        '<h2>Edit a record</h2><div>Go to <a href="https://x.y">Domains</a>.</div>'
        "<ol><li>Click <strong>Edit</strong></li><li>Save</li></ol>"
    )

    assert html_to_text(html) == "## Edit a record\nGo to Domains.\n1. Click Edit\n2. Save"


def test_nested_bullets_stay_under_their_step():
    html = "<ol><li><p>Choose a type:</p><ul><li>MX</li><li>CNAME</li></ul></li><li>Save</li></ol>"

    assert html_to_text(html) == "1. Choose a type:\n  - MX\n  - CNAME\n2. Save"


def test_scripts_and_extra_whitespace_are_dropped():
    html = "<style>p{}</style><p>Wait&nbsp;up to\n   48 hours.</p><script>track()</script>"

    assert html_to_text(html) == "Wait up to 48 hours."


def test_invisible_characters_and_stray_indents_are_dropped():
    html = "<div>\ufeffOpen Domains.</div><div> <a>Go to Domains</a></div>"

    assert html_to_text(html) == "Open Domains.\nGo to Domains"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Refund Policy for Wix Domains", True),
        ("Changing Your Premium or Studio Plan", True),
        ("Google Workspace: Choosing a Plan", True),
        ("Wix Bookings: Setting Up Your Calendar", False),
        ("Wix Invoices: Creating an Invoice", False),
        ("Wix Retail POS: Issuing Refunds", False),
        ("Pricing Plans: Creating a Plan", False),
    ],
)
def test_scope_is_what_customers_pay_wix_for(title, expected):
    assert in_scope(title) is expected
