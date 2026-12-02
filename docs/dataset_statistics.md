# Stage 6 dataset statistics

Measured on Debian on 2026-12-02 from the schema v1 manifest generated with seed **20261202**.

**500 image–registration pairs from 50 fictional source families and 175 unique JPEGs.** A control and several altered registrations deliberately reference the same image within each family. All three splits contain each of the ten categories in the same proportions.

- **Train/development** has 350 pairs from 35 families, with 122 images. It contains 180 clean and 170 degraded pairs.
- **Validation** has 70 pairs from 7 families, with 24 images. It contains 30 clean and 40 degraded pairs.
- **Test** has 80 pairs from 8 families, with 29 images. It contains 40 clean and 40 degraded pairs.

There are **50 pairs per category**. The expected outcomes are:

- **50 consistent** pairs.
- **350 inconsistent** pairs. They include 50 each for numeric amount, written amount, date, recipient, bank or issuer, document type, and transaction purpose. Of the 50 written-amount cases, 25 change the submitted words and 25 change the image words, creating an internal contradiction.
- **100 uncertain** pairs, evenly divided between missing and unreadable required fields.

The 500 pairs include **250 clean and 250 degraded** cases. Difficulty comprises 200 easy, 200 medium and 100 hard pairs. The document mix is 170 cheque, 170 receipt and 160 voucher pairs. Image digit coverage is 160 Persian, 170 Arabic-Indic and 170 Western. Persian and Arabic kaf/yeh styles each appear in 250 pairs. The three layouts appear in 180, 170 and 150 pairs.

The JPEGs and manifest total **12,485,852 bytes** (11.9 MiB) before filesystem overhead. Generation took about **17 seconds** in a network-disabled Docker container limited to two CPUs and 1 GiB of RAM on the Debian host. Generation with the same seed produced a byte-identical manifest and byte-identical JPEGs in a second run. The published manifest SHA-256 is `8bd17545cc41ecd3afc02b5452e4bed32fcd1ab7b13a6685c2bf6a4e13851399`.

**All 36 tests passed in Docker**, including five dataset tests. Validation checked image decoding and hashes, unique IDs, family and identity isolation, expected label counts, field contradictions and coverage states, digit and script coverage, and representative Persian number words. Visual spot checks included a clean receipt, a rotated cheque, and an obscured field. These results validate corpus construction. Real-document coverage and model accuracy remain unmeasured.

See the [dataset design and Docker commands](dataset_design.md) for schema, scope, and reproduction.
