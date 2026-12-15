"""Tests for Sri Lankan bus and railway ticket recognition (never inventing missing fields)."""

from __future__ import annotations

from extraction.tickets.extractor import TransportTicketExtractor


def test_sltb_bus_ticket_full_extraction():
    text = """
    SLTB - SRI LANKA TRANSPORT BOARD
    BUS TICKET
    Ticket No: SLTB-88241
    Route No: 138
    Date: 14/12/2026  Time: 08:15
    From: Maharagama
    To: Pettah
    Passengers: 1
    Fare: Rs. 150.00
    """
    ticket = TransportTicketExtractor().extract(text)
    assert ticket.ticket_subtype == "sltb_bus"
    assert ticket.transport_operator.value == "SLTB (Sri Lanka Transport Board)"
    assert ticket.ticket_number.value == "SLTB-88241"
    assert ticket.route_number.value == "138"
    assert ticket.date.value == "2026-12-14"
    assert ticket.time.value == "08:15"
    assert ticket.origin.value == "Maharagama"
    assert ticket.destination.value == "Pettah"
    assert ticket.passenger_count.value == 1
    assert ticket.ticket_fare.value == 150.0
    assert ticket.currency.value == "LKR"
    assert ticket.suggested_category.category == "Transport"
    assert ticket.suggested_category.subcategory == "Public Transport"


def test_damaged_ticket_returns_null_for_missing_fields():
    # Intentionally omits route_number, origin, destination, time, and passenger_count
    text = """
    SRI LANKA RAILWAYS
    Date: 12/12/2026
    Fare: LKR 400.00
    """
    ticket = TransportTicketExtractor().extract(text)
    assert ticket.ticket_subtype == "railway"
    assert ticket.transport_operator.value == "Sri Lanka Railways"
    assert ticket.ticket_fare.value == 400.0
    assert ticket.origin.value is None
    assert ticket.destination.value is None
    assert ticket.route_number.value is None
    assert ticket.time.value is None
    assert ticket.passenger_count.value is None
