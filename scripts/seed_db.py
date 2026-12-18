"""Idempotent synthetic data seeder for AskBiz PostgreSQL database."""

from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from faker import Faker
from sqlalchemy import func, select, text

from app.config import get_settings
from app.db.models import Category, Customer, Order, OrderItem, Payment, Product
from app.db.session import init_db, rw_session

CATEGORIES_DATA: list[tuple[str, str]] = [
    ("Electronics", "Laptops, monitors, tablets, hubs, and everyday tech devices."),
    ("Home Office", "Ergonomic desks, chairs, lighting, and workstation organization."),
    ("Kitchen & Dining", "Coffee gear, smart kettles, blenders, and cookware."),
    ("Audio & Headphones", "Wireless headphones, studio speakers, microphones, and earbuds."),
    ("Smart Home", "Connected thermostats, security cameras, lighting, and sensors."),
    ("Fitness & Outdoors", "Smart watches, resistance equipment, hydration, and trail gear."),
    ("Travel & Luggage", "Carry-on bags, tech organizers, adapters, and packing cubes."),
    ("Accessories", "Braided USB-C cables, chargers, laptop sleeves, and stands."),
]

# 60 realistic fictional products: (category_name, sku, name, price, stock, is_active)
PRODUCTS_DATA: list[tuple[str, str, str, str, int, bool]] = [
    # Electronics (8)
    ("Electronics", "ABZ-ELEC-001", "AeroView 27-Inch 4K USB-C Monitor", "379.99", 42, True),
    ("Electronics", "ABZ-ELEC-002", "HyperDock 11-in-1 Thunderbolt Hub", "129.99", 85, True),
    ("Electronics", "ABZ-ELEC-003", "SlatePad 11 Productivity Tablet", "329.00", 30, True),
    ("Electronics", "ABZ-ELEC-004", "VoltCore 140W GaN Dual-Port Charger", "79.99", 140, True),
    ("Electronics", "ABZ-ELEC-005", "PocketSSD 2TB NVMe External Drive", "164.50", 65, True),
    ("Electronics", "ABZ-ELEC-006", "PrecisionScan Portable Document Scanner", "149.00", 18, True),
    ("Electronics", "ABZ-ELEC-007", "StreamCam Pro 4K Autofocus Webcam", "119.99", 0, True),
    ("Electronics", "ABZ-ELEC-008", "LegacyLink Mini DisplayPort Adapter Gen 1", "24.99", 0, False),
    # Home Office (8)
    ("Home Office", "ABZ-HOFF-001", "ErgoLift Electric Standing Desk Frame", "429.00", 24, True),
    ("Home Office", "ABZ-HOFF-002", "LumbarFlex Mesh Ergonomic Task Chair", "349.99", 36, True),
    ("Home Office", "ABZ-HOFF-003", "KeyCraft Low-Profile Mechanical Keyboard", "139.50", 72, True),
    ("Home Office", "ABZ-HOFF-004", "GlideTrack Vertical Wireless Mouse", "64.99", 95, True),
    ("Home Office", "ABZ-HOFF-005", "HaloBar LED Monitor Light Bar", "54.99", 110, True),
    ("Home Office", "ABZ-HOFF-006", "DualArm Gas-Spring Monitor Mount", "89.00", 58, True),
    ("Home Office", "ABZ-HOFF-007", "FeltDesk Acoustic Privacy Divider", "74.00", 44, True),
    ("Home Office", "ABZ-HOFF-008", "Bamboo Riser Desk Shelf 42-Inch", "94.99", 31, True),
    # Kitchen & Dining (8)
    ("Kitchen & Dining", "ABZ-KITC-001", "BaristaFlow Precision Pour-Over Kettle", "89.99", 64, True),
    ("Kitchen & Dining", "ABZ-KITC-002", "BurrMaster Conical Coffee Grinder", "149.99", 39, True),
    ("Kitchen & Dining", "ABZ-KITC-003", "CrispAir 6-Quart Digital Air Fryer", "134.00", 52, True),
    ("Kitchen & Dining", "ABZ-KITC-004", "BlendPure High-Torque Countertop Blender", "189.50", 28, True),
    ("Kitchen & Dining", "ABZ-KITC-005", "CastChef Enameled Dutch Oven 5.5Qt", "119.00", 41, True),
    ("Kitchen & Dining", "ABZ-KITC-006", "ThermoProbe Smart Wireless Meat Thermometer", "69.99", 88, True),
    ("Kitchen & Dining", "ABZ-KITC-007", "ScaleExact 0.1g Digital Coffee Scale", "39.99", 120, True),
    ("Kitchen & Dining", "ABZ-KITC-008", "Classic Press Glass French Press 1L", "34.50", 75, True),
    # Audio & Headphones (8)
    ("Audio & Headphones", "ABZ-AUDI-001", "QuietWave ANC Over-Ear Headphones", "249.99", 55, True),
    ("Audio & Headphones", "ABZ-AUDI-002", "PulseBuds Pro Wireless Earbuds", "149.00", 92, True),
    ("Audio & Headphones", "ABZ-AUDI-003", "StudioDesk Compact Active Speakers (Pair)", "199.99", 33, True),
    ("Audio & Headphones", "ABZ-AUDI-004", "ClearCast USB-C Podcast Microphone", "109.00", 61, True),
    ("Audio & Headphones", "ABZ-AUDI-005", "SoundBar Mini Desktop Audio Bar", "84.99", 47, True),
    ("Audio & Headphones", "ABZ-AUDI-006", "OpenRun Bone-Conduction Sport Headphones", "129.00", 53, True),
    ("Audio & Headphones", "ABZ-AUDI-007", "HiFiDAC Portable Headphone Amplifier", "79.50", 29, True),
    ("Audio & Headphones", "ABZ-AUDI-008", "QuietWave Studio Gen 1 Wired Edition", "159.00", 0, False),
    # Smart Home (7)
    ("Smart Home", "ABZ-SMRT-001", "ClimaSense Learning Wi-Fi Thermostat", "179.99", 40, True),
    ("Smart Home", "ABZ-SMRT-002", "WatchGuard 2K Indoor Pan-Tilt Camera", "69.99", 105, True),
    ("Smart Home", "ABZ-SMRT-003", "AuraGlow Matter RGBW Smart Bulb 4-Pack", "49.99", 160, True),
    ("Smart Home", "ABZ-SMRT-004", "SafeLock Keypad Smart Deadbolt", "219.00", 27, True),
    ("Smart Home", "ABZ-SMRT-005", "LeakAlert Smart Water Sensor 3-Pack", "59.99", 78, True),
    ("Smart Home", "ABZ-SMRT-006", "AirPure HEPA-13 Smart Room Purifier", "199.00", 35, True),
    ("Smart Home", "ABZ-SMRT-007", "PowerStrip 6-Outlet Matter Surge Protector", "44.99", 130, True),
    # Fitness & Outdoors (7)
    ("Fitness & Outdoors", "ABZ-FITN-001", "StridePulse GPS Multisport Watch", "229.99", 46, True),
    ("Fitness & Outdoors", "ABZ-FITN-002", "RecoveryGun Deep-Tissue Massage Gun", "119.99", 68, True),
    ("Fitness & Outdoors", "ABZ-FITN-003", "IronFlex Adjustable Dumbbell Pair 50lb", "299.00", 19, True),
    ("Fitness & Outdoors", "ABZ-FITN-004", "TrailFlask Vacuum Insulated Bottle 32oz", "32.99", 210, True),
    ("Fitness & Outdoors", "ABZ-FITN-005", "GripMat Natural Cork Yoga Mat 6mm", "68.00", 84, True),
    ("Fitness & Outdoors", "ABZ-FITN-006", "BeaconLite Rechargeable Headlamp 800Lm", "42.50", 97, True),
    ("Fitness & Outdoors", "ABZ-FITN-007", "SpeedRope Weighted Ball-Bearing Jump Rope", "24.99", 145, True),
    # Travel & Luggage (7)
    ("Travel & Luggage", "ABZ-TRVL-001", "RoamLite Hardside Carry-On Spinner 22-Inch", "219.99", 37, True),
    ("Travel & Luggage", "ABZ-TRVL-002", "NomadPack 28L TSA-Friendly Tech Backpack", "139.00", 62, True),
    ("Travel & Luggage", "ABZ-TRVL-003", "WorldPlug Universal Travel Adapter 65W", "49.99", 125, True),
    ("Travel & Luggage", "ABZ-TRVL-004", "CompressCube 6-Piece Packing Organizer Set", "36.99", 175, True),
    ("Travel & Luggage", "ABZ-TRVL-005", "TechFolio Weatherproof Cable & Gear Pouch", "34.00", 112, True),
    ("Travel & Luggage", "ABZ-TRVL-006", "CloudRest Memory Foam Travel Neck Pillow", "29.99", 138, True),
    ("Travel & Luggage", "ABZ-TRVL-007", "TrackTag Slim Luggage Tracker 2-Pack", "44.99", 0, True),
    # Accessories (7)
    ("Accessories", "ABZ-ACCS-001", "BraidedLink USB-C 240W Cable 6ft (2-Pack)", "22.99", 240, True),
    ("Accessories", "ABZ-ACCS-002", "MagStand Foldable Magnetic Phone Dock", "34.99", 155, True),
    ("Accessories", "ABZ-ACCS-003", "WoolShield 14-Inch Laptop Sleeve", "29.50", 128, True),
    ("Accessories", "ABZ-ACCS-004", "CleanKit Screen & Keyboard Care Spray", "16.99", 190, True),
    ("Accessories", "ABZ-ACCS-005", "AluStand Ventilated Aluminum Laptop Riser", "44.00", 87, True),
    ("Accessories", "ABZ-ACCS-006", "PowerBrick 20000mAh USB-C Power Bank", "59.99", 104, True),
    ("Accessories", "ABZ-ACCS-007", "CardGuard RFID Aluminum Slim Wallet Gen 1", "19.99", 0, False),
]

COUNTRY_WEIGHTS: list[tuple[str, int]] = [
    ("United States", 52),
    ("Canada", 14),
    ("United Kingdom", 10),
    ("Germany", 7),
    ("Australia", 6),
    ("Japan", 4),
    ("France", 4),
    ("Netherlands", 3),
]

NUM_CUSTOMERS = 150
NUM_ORDERS = 1000
ORDER_START_ID = 1000
SPECIAL_DELAYED_ORDER_ID = 1042


def _slugify_email_local(name: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "." for ch in name)
    parts = [p for p in cleaned.split(".") if p]
    return ".".join(parts) or "customer"


def _weighted_choice(rng: random.Random, options: list[tuple[str, int]]) -> str:
    values = [opt[0] for opt in options]
    weights = [opt[1] for opt in options]
    return rng.choices(values, weights=weights, k=1)[0]


def _sync_identity_sequences(session: Any) -> None:
    """Align PostgreSQL identity sequences with current max primary keys."""
    tables = [
        "customers",
        "categories",
        "products",
        "orders",
        "order_items",
        "payments",
    ]
    for table_name in tables:
        session.execute(
            text(
                f"""
                SELECT setval(
                    pg_get_serial_sequence('{table_name}', 'id'),
                    COALESCE((SELECT MAX(id) FROM {table_name}), 1),
                    true
                )
                """
            )
        )


def seed_database(reset: bool = False, seed: int | None = None) -> dict[str, Any]:
    """Seed fictional AskBiz e-commerce data deterministically."""
    settings = get_settings()
    effective_seed = settings.faker_seed if seed is None else seed

    # Ensure schema, constraints, and askbiz_readonly role exist before seeding
    init_db()

    with rw_session() as session:
        existing_counts = {
            "customers": session.scalar(select(func.count(Customer.id))) or 0,
            "categories": session.scalar(select(func.count(Category.id))) or 0,
            "products": session.scalar(select(func.count(Product.id))) or 0,
            "orders": session.scalar(select(func.count(Order.id))) or 0,
            "order_items": session.scalar(select(func.count(OrderItem.id))) or 0,
            "payments": session.scalar(select(func.count(Payment.id))) or 0,
        }

        if not reset and any(count > 0 for count in existing_counts.values()):
            return {
                "skipped": True,
                "reason": "Database already contains seeded rows (pass --reset to recreate).",
                "counts": existing_counts,
            }

        if reset:
            session.execute(
                text(
                    "TRUNCATE TABLE payments, order_items, orders, products, "
                    "categories, customers RESTART IDENTITY CASCADE"
                )
            )
            session.flush()

        rng = random.Random(effective_seed)
        Faker.seed(effective_seed)
        fake = Faker()
        fake.seed_instance(effective_seed)

        now = datetime.now(timezone.utc).replace(microsecond=0)
        today = now.date()

        # 1. Categories (8)
        categories_by_name: dict[str, Category] = {}
        category_objs: list[Category] = []
        for cat_name, cat_desc in CATEGORIES_DATA:
            cat = Category(name=cat_name, description=cat_desc)
            categories_by_name[cat_name] = cat
            category_objs.append(cat)
        session.add_all(category_objs)
        session.flush()

        # 2. Products (60)
        product_objs: list[Product] = []
        for idx, (cat_name, sku, prod_name, price_str, stock, is_active) in enumerate(
            PRODUCTS_DATA
        ):
            prod_created = now - timedelta(days=rng.randint(190, 365))
            product_objs.append(
                Product(
                    sku=sku,
                    name=prod_name,
                    category_id=categories_by_name[cat_name].id,
                    unit_price=Decimal(price_str),
                    stock_quantity=stock,
                    is_active=is_active,
                    created_at=prod_created,
                )
            )
        session.add_all(product_objs)
        session.flush()

        active_products = [p for p in product_objs if p.is_active]

        # 3. Customers (150)
        customer_objs: list[Customer] = []
        for idx in range(1, NUM_CUSTOMERS + 1):
            full_name = fake.name()
            local = _slugify_email_local(full_name)
            email = f"{local}.{idx:03d}@askbiz-customer.example"
            country = _weighted_choice(rng, COUNTRY_WEIGHTS)
            city = fake.city()
            cust_created = now - timedelta(days=rng.randint(185, 365))
            customer_objs.append(
                Customer(
                    full_name=full_name,
                    email=email,
                    country=country,
                    city=city,
                    created_at=cust_created,
                )
            )
        session.add_all(customer_objs)
        session.flush()

        # 4. Orders (1,000 -> IDs 1000..1999), Order Items (~2,500), Payments (1,000)
        order_objs: list[Order] = []
        order_item_objs: list[OrderItem] = []
        payment_objs: list[Payment] = []

        for offset in range(NUM_ORDERS):
            order_id = ORDER_START_ID + offset

            if order_id == SPECIAL_DELAYED_ORDER_ID:
                # Guaranteed late/delayed order #1042 for mixed SQL + Policy queries
                customer = customer_objs[41]
                order_date = now - timedelta(days=10, hours=3)
                shipping_method = "express"
                promised_delivery_date = (order_date + timedelta(days=3)).date()
                actual_delivery_date = None
                status = "delayed"

                chosen_products = [product_objs[0], product_objs[24]]
                quantities = [1, 1]
                order_total = Decimal("0.00")
                for prod, qty in zip(chosen_products, quantities, strict=True):
                    line_total = (Decimal(qty) * prod.unit_price).quantize(Decimal("0.01"))
                    order_total += line_total
                    order_item_objs.append(
                        OrderItem(
                            order_id=order_id,
                            product_id=prod.id,
                            quantity=qty,
                            unit_price=prod.unit_price,
                            line_total=line_total,
                        )
                    )

                order_objs.append(
                    Order(
                        id=order_id,
                        customer_id=customer.id,
                        status=status,
                        order_date=order_date,
                        promised_delivery_date=promised_delivery_date,
                        actual_delivery_date=actual_delivery_date,
                        total_amount=order_total,
                        shipping_method=shipping_method,
                    )
                )
                payment_objs.append(
                    Payment(
                        order_id=order_id,
                        payment_method="credit_card",
                        amount=order_total,
                        status="paid",
                        paid_at=order_date + timedelta(minutes=4),
                    )
                )
                continue

            customer = rng.choice(customer_objs)
            days_ago = rng.randint(0, 179)
            seconds_back = rng.randint(60, 86399) if days_ago > 0 else rng.randint(60, 36000)
            order_date = min(
                now - timedelta(days=days_ago) + timedelta(seconds=rng.randint(0, 3600)),
                now - timedelta(minutes=5),
            )
            if days_ago == 0:
                order_date = now - timedelta(seconds=seconds_back)

            shipping_method = _weighted_choice(
                rng,
                [("standard", 60), ("express", 28), ("overnight", 12)],
            )
            lead_days = {
                "standard": rng.randint(5, 7),
                "express": rng.randint(2, 3),
                "overnight": 1,
            }[shipping_method]
            promised_delivery_date = order_date.date() + timedelta(days=lead_days)

            if days_ago >= 14:
                status = _weighted_choice(
                    rng,
                    [("delivered", 82), ("delayed", 6), ("cancelled", 6), ("refunded", 6)],
                )
            elif days_ago >= 4:
                status = _weighted_choice(
                    rng,
                    [
                        ("delivered", 46),
                        ("shipped", 24),
                        ("processing", 12),
                        ("delayed", 10),
                        ("cancelled", 4),
                        ("refunded", 4),
                    ],
                )
            else:
                status = _weighted_choice(
                    rng,
                    [("pending", 36), ("processing", 34), ("shipped", 20), ("cancelled", 5), ("delivered", 5)],
                )

            # Ensure delayed orders are genuinely past their promised delivery date
            if status == "delayed" and promised_delivery_date >= today:
                status = "shipped"

            actual_delivery_date = None
            if status == "delivered":
                is_late = rng.random() < 0.12
                if is_late:
                    candidate = promised_delivery_date + timedelta(days=rng.randint(1, 4))
                else:
                    candidate = promised_delivery_date - timedelta(days=rng.randint(0, 2))
                candidate = max(candidate, order_date.date())
                actual_delivery_date = min(candidate, today)

            # ~2.50 items per order => ~2,500 order_items total
            num_items = rng.choices([1, 2, 3, 4], weights=[15, 35, 35, 15], k=1)[0]
            chosen_products = rng.sample(active_products, k=num_items)

            order_total = Decimal("0.00")
            for prod in chosen_products:
                qty = rng.choices([1, 2, 3], weights=[70, 22, 8], k=1)[0]
                line_total = (Decimal(qty) * prod.unit_price).quantize(Decimal("0.01"))
                order_total += line_total
                order_item_objs.append(
                    OrderItem(
                        order_id=order_id,
                        product_id=prod.id,
                        quantity=qty,
                        unit_price=prod.unit_price,
                        line_total=line_total,
                    )
                )

            order_objs.append(
                Order(
                    id=order_id,
                    customer_id=customer.id,
                    status=status,
                    order_date=order_date,
                    promised_delivery_date=promised_delivery_date,
                    actual_delivery_date=actual_delivery_date,
                    total_amount=order_total,
                    shipping_method=shipping_method,
                )
            )

            payment_method = _weighted_choice(
                rng,
                [("credit_card", 50), ("debit_card", 22), ("paypal", 20), ("gift_card", 8)],
            )
            if status == "refunded":
                pay_status = "refunded"
                paid_at = order_date + timedelta(minutes=rng.randint(1, 20))
            elif status == "cancelled":
                pay_status = rng.choice(["failed", "refunded"])
                paid_at = (
                    None
                    if pay_status == "failed"
                    else order_date + timedelta(minutes=rng.randint(1, 20))
                )
            elif status == "pending":
                pay_status = _weighted_choice(rng, [("pending", 60), ("paid", 40)])
                paid_at = (
                    None
                    if pay_status == "pending"
                    else order_date + timedelta(minutes=rng.randint(1, 20))
                )
            else:
                pay_status = "paid"
                paid_at = order_date + timedelta(minutes=rng.randint(1, 20))

            payment_objs.append(
                Payment(
                    order_id=order_id,
                    payment_method=payment_method,
                    amount=order_total,
                    status=pay_status,
                    paid_at=paid_at,
                )
            )

        session.add_all(order_objs)
        session.flush()
        session.add_all(order_item_objs)
        session.add_all(payment_objs)
        session.flush()

        _sync_identity_sequences(session)

        final_counts = {
            "customers": len(customer_objs),
            "categories": len(category_objs),
            "products": len(product_objs),
            "orders": len(order_objs),
            "order_items": len(order_item_objs),
            "payments": len(payment_objs),
        }

    return {
        "skipped": False,
        "seed": effective_seed,
        "counts": final_counts,
        "order_1042": {
            "id": SPECIAL_DELAYED_ORDER_ID,
            "status": "delayed",
            "shipping_method": "express",
        },
    }


def main() -> None:
    """CLI entrypoint for seeding synthetic e-commerce data."""
    parser = argparse.ArgumentParser(description="Seed synthetic data into AskBiz PostgreSQL.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Truncate all business tables with RESTART IDENTITY CASCADE before seeding.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override FAKER_SEED from environment.",
    )
    args = parser.parse_args()

    result = seed_database(reset=args.reset, seed=args.seed)
    if result["skipped"]:
        print(result["reason"])
    else:
        print(f"Seeded AskBiz database (seed={result['seed']}):")
    for table_name, count in result["counts"].items():
        print(f"  - {table_name}: {count}")
    if not result["skipped"]:
        print(f"  - guaranteed delayed order: #{result['order_1042']['id']}")


if __name__ == "__main__":
    main()
