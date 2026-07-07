import os 
from transformers import pipeline

def main():
    model_path = "./sacuvani_bertic_ner_model"

    if not os.path.exists(model_path):
        print(f"[GREŠKA] Folder {model_path} ne postoji.")
        print("Prvo pokreni treniranje modela")
        return

    print("Učitavanje istreniranog BERTić NER modela...")

    print("-" * 50)
    print("TESTIRANJE MODELA")
    print("-" * 50)

    try:
        ner_system = pipeline(
            "token-classification",
            model = model_path,
            tokenizer = model_path,
            aggregation_strategy = "simple"
        )
    except Exception as e:
        print(f"Greška prilikom učitavanja modela:\n{e}")
        return

    tekst = input("Unesite tekst za analizu:\n")
    if tekst.strip() == "":
        tekst = "Novak Đoković osvojio je turnir u Beogradu."

    print(f"\nAnaliziram tekst: '{tekst}'")
    rezultati = ner_system(tekst)

    if len(rezultati) == 0:
        print("\nNisu pronađeni imenovani entiteti.")
        return

    print("\nPronađeni entiteti:")
    print("-" * 50)

    print(f"Ukupan broj pronađenih entiteta: {len(rezultati)}\n")
    print("-" * 50)

    nazivi = {
        "per": "Osoba",
        "loc": "Lokacija",
        "org": "Organizacija",
        "misc": "Ostalo",
        "deriv-per": "Izvedenica osobe"
    }

    ikone = {
        "per": "👤",
        "loc": "📍",
        "org": "🏢",
        "misc": "🏷",
        "deriv-per": "👤"
}

    for entitet in rezultati:
        tip = entitet["entity_group"]
        print(f"Tekst       : {entitet['word']}")
        print(f"Klasa       : {ikone.get(tip,'')} {nazivi.get(tip, tip)}")
        print(f"Pouzdanost  : {entitet['score'] * 100:.2f}%")
        print("-" * 50)

    print("\nAnaliza uspešno završena.")

if __name__ == "__main__":
    main()