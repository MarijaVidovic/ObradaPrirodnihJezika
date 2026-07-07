import time
import torch
import pandas as pd
from transformers import AutoTokenizer, DataCollatorForTokenClassification
from transformers import AutoModelForTokenClassification, TrainingArguments, Trainer
from datasets import Dataset
from datasets import DatasetDict
from sklearn.model_selection import train_test_split
import evaluate
import numpy as np
from transformers import pipeline

def ucitaj_setimes(putanja):
    recenice = []
    oznake = []

    tokeni = []
    tagovi = []

    with open(putanja, "r", encoding="utf-8") as fajl:
        for linija in fajl:
            linija = linija.strip()
            if linija.startswith("#"):
                continue
            if linija == "":
                if tokeni:
                    recenice.append(tokeni)
                    oznake.append(tagovi)
                tokeni = []
                tagovi = []

                continue
            
            delovi = linija.split("\t")
                
            token = delovi[1]
            ner = delovi[-1]
            tokeni.append(token)
            tagovi.append(ner)
    
    return recenice, oznake

def napravi_labele(oznake):
    sve_oznake = list(
        dict.fromkeys(
            oznaka for recenica in oznake for oznaka in recenica
        )
    )

    label2id = {oznaka: i for i, oznaka in enumerate(sve_oznake)}

    id2label = {i: oznaka for oznaka, i in label2id.items()}

    return sve_oznake, label2id, id2label

def pretvori_oznake_u_id(oznake, label2id):
    nove_oznake = []
    for recenica in oznake:
        nova_recenica = []
        for oznaka in recenica:
            nova_recenica.append(label2id[oznaka])
        
        nove_oznake.append(nova_recenica)
    return nove_oznake

def napravi_dataset(recenice, oznake_id):
    return Dataset.from_dict({"tokens": recenice, "ner_tags": oznake_id})

def podeli_dataset(dataset):
    train_test = dataset.train_test_split(test_size=0.20, seed=42)
    valid_test = train_test["test"].train_test_split(test_size=0.50, seed=42)
    return DatasetDict({
        "train": train_test["train"],
        "validation": valid_test["train"],
        "test": valid_test["test"]
    })
    
    

def main():
    recenice, oznake = ucitaj_setimes("podaci/set.sr.conll")

    label_list, label2id, id2label = napravi_labele(oznake)
    oznake_id = pretvori_oznake_u_id(oznake, label2id)
    dataset = napravi_dataset(recenice, oznake_id)
    dataset = podeli_dataset(dataset)
    print("Dataset: ", dataset)

    print("\n---  Učitavanje regionalnog BERTić tokenizatora ---")
    model_checkpoint = "classla/bcms-bertic"
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True)
        labels = []
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            labels.append(label_ids)
        tokenized_inputs["labels"] = labels
        return tokenized_inputs
    
    print("Preprocesiranje i tokenizacija podataka u toku...")
    tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)
    print(tokenized_dataset)

    print("\n--- Inicijalizacija modela i metrika ---")
    model = AutoModelForTokenClassification.from_pretrained(
        model_checkpoint, num_labels=len(label_list), id2label=id2label, label2id=label2id
    )

    metric = evaluate.load("seqeval")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)

        true_predictions = [
            [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]

        results = metric.compute(predictions=true_predictions, references=true_labels)
        print("\nRezultati po klasama:")

        for klasa in results:
            if isinstance(results[klasa], dict):
                print(f"{klasa}: {results[klasa]}")

        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"]
        }
    
        

    print("\n--- Podešavanje trening parametara ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Trening će se izvršiti na uređaju: {device.upper()}")

    training_args = TrainingArguments(
        output_dir="bertic_ner_sr",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=5,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        seed=42,
        use_cpu=(device=="cpu")    
    )
    

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("\n--- Pokretanje Fino podešavanja (Fine-tuning) ---")
    trainer.train()

    print("\n--- Evaluacija na test podacima ---")
    test_results = trainer.evaluate(tokenized_dataset["test"])
    print("\nFinalni rezultati na test skupu:")
    print(f"Precision: {test_results['eval_precision']:.4f}")
    print(f"Recall:    {test_results['eval_recall']:.4f}")
    print(f"F1-Score:  {test_results['eval_f1']:.4f}")
    print(f"Accuracy:  {test_results['eval_accuracy']:.4f}")

    print("\n--- 7. Ćuvanje istreniranog modela na disk ---")
    izlazni_folder = "./sacuvani_bertic_ner_model"

    trainer.save_model(izlazni_folder)
    tokenizer.save_pretrained(izlazni_folder)
    print(f"Uspešno sačuvano! Model te čeka u folderu: {izlazni_folder}")

    print("\n--- Primer rada istreniranog modela ---")
    ner = pipeline("ner", model=izlazni_folder, tokenizer=izlazni_folder, aggregation_strategy="simple")
    tekst = "Novak Đoković osvojio je turnir u Beogradu."
    rezultat = ner(tekst)
    print("\nPrimer rada modela")

    for entitet in rezultat:
        print(entitet)
    


if __name__ == "__main__":
    main()