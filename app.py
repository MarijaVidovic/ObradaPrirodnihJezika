import streamlit as st
import os
from transformers import pipeline
from collections import Counter
import pandas as pd
import time
from annotated_text import annotated_text

st.set_page_config(page_title = "NER - BERTIć", page_icon="🔍",layout = "wide")

def prikazi_sidebar(model_path):
    st.sidebar.title("📚 Informacije o projektu")

    st.sidebar.markdown("""
    ### Seminarski rad

    **Predmet:**  
    Obrada prirodnih jezika

    **Studijski program:**  
    Veštačka inteligencija i mašinsko učenje

    **Student:**  
    Marija Vidović

    **Model:**  
    CLASSLA BERTić

    **Arhitektura:**  
    ELECTRA

    **Skup podataka:**
    SETimes.SR

    **Biblioteke:**  
    - Transformers
    - PyTorch
    - Streamlit
    """)

    st.sidebar.markdown("---")

    st.sidebar.metric(
        "NER klase",
        4
    )

    
    if os.path.exists(model_path):
        st.sidebar.success("🟢 Model uspešno učitan")
    else:
        st.sidebar.error("🔴 Model nije pronađen")

def prikazi_primere():
    st.caption("Kliknite na jedan od primera ili unesite sopstveni tekst.")
    st.markdown("### 📑 Brzi primeri")
    col1,col2,col3 = st.columns(3)
    if col1.button("Sport"):
        st.session_state["tekst"] = "Novak Đoković osvojio je turnir u Beogradu."
    if col2.button("Univerzitet"):
        st.session_state["tekst"] = "Studenti Univerziteta u Beogradu učestvovali su na konferenciji."
    if col3.button("Kompanija"):
        st.session_state["tekst"] = "Kompanija Microsoft otvorila je kancelariju u Beogradu."

def prikazi_statistiku(rezultati):
    brojac = Counter(ent["entity_group"] for ent in rezultati)
    per = brojac.get("per", 0)
    loc = brojac.get("loc", 0)
    org = brojac.get("org", 0)
    misc = brojac.get("misc", 0)
    deriv = brojac.get("deriv-per", 0)
    leva, desna = st.columns([1, 2])
    with leva:
        st.markdown("## 📊 Statistika")
        c1,c2 = st.columns(2)
        c1.metric("Ukupno", len(rezultati))
        c2.metric("👤 PER", per)
        c3, c4 = st.columns(2)
        c3.metric("📍 LOC", loc)
        c4.metric("🏢 ORG", org)

        st.metric("🏷 MISC", misc)
        st.metric("👤 DERIV", deriv)

    with desna:
        st.markdown("## 📈 Statistička raspodela entiteta")
        grafik = pd.DataFrame(
            {
                "Klasa": ["PER","LOC","ORG","MISC","DERIV"],
                "Broj entiteta": [per, loc, org, misc, deriv]
            }
        )

        st.bar_chart(grafik.set_index("Klasa"))

        with st.expander("ℹ Objašnjenje oznaka"):
            st.markdown("""
                - 👤 **PER** – osobe
                - 📍 **LOC** – geografske lokacije
                - 🏢 **ORG** – organizacije i institucije
                - 🏷 **MISC** – ostali imenovani entiteti
                - 👤 **DERIV-PER** – izvedenice od ličnih imena
""")

        st.markdown("---")

def prikazi_tabelu(rezultati):
    st.markdown("## 📋 Tabelarni prikaz rezultata")
    izbor = st.selectbox(
        "Prikaži rezultate:",
        ["Sve", "per", "loc", "org", "misc", "deriv-per"]
    )
    prikaz = []
    for ent in rezultati:
        if izbor != "Sve" and ent["entity_group"] != izbor:
            continue
        prikaz.append({
            "Entitet": ent["word"],
            "Klasa": ent["entity_group"],
            "Pouzdanost": f"{ent['score']*100:.2f}%"
        })
    st.dataframe(prikaz, use_container_width=True, hide_index=True)
    return prikaz

def prikazi_detaljan_prikaz(rezultati):
    st.markdown("## 🔍 Detaljan prikaz")

    ikone = {
            "per":"👤",
            "loc":"📍",
            "org":"🏢",
            "misc":"🏷",
            "deriv-per":"👤"
        }
    
    nazivi = {
        "per":"Osoba",
        "loc":"Lokacija",
        "org":"Organizacija",
        "misc":"Ostalo",
        "deriv-per":"Izvedenica osobe"
    }

    for ent in rezultati:
        with st.container():
            st.markdown(f"**Entitet:** {ent['word']}")
            st.markdown(f"**Klasa:** {ikone.get(ent['entity_group'],'')} {nazivi.get(ent['entity_group'])}")
            st.progress(int(ent["score"] * 100))
            st.caption(f"Pouzdanost: {ent['score']*100:.2f}%")
            st.markdown("---")

def preuzmi_csv(prikaz):
    csv = (
            pd.DataFrame(prikaz)
            .to_csv(index=False)
            .encode("utf-8-sig")
        )
    
    st.success("CSV fajl je spreman za preuzimanje.")
    st.download_button(
        "📥 Preuzmi rezultate (CSV)",
            csv,
            file_name="ner_rezultati.csv",
            mime="text/csv",
            use_container_width=True
    )
    st.markdown("---")
    

def prikazi_naslov():
    st.title("🔍 Named Entity Recognition (NER)")
    st.markdown("""
    ### Automatska ekstrakcija imenovanih entiteta primenom BERTić modela

    Ova aplikacija koristi **CLASSLA BERTić** model zasnovan na
    **ELECTRA arhitekturi** za automatsko prepoznavanje:

    - 👤 osoba (per)
    - 📍 lokacija (loc)
    - 🏢 organizacija (org)
    - 🏷 ostali entiteti (misc)
    - 👤 izvedenice od ličnih imena (deriv-per)
    """)

def prikazi_oznacen_tekst(tekst, rezultati):
    elementi = []
    poslednji = 0

    for ent in rezultati:
        start = ent.get("start")
        end = ent.get("end")
        if start is None or end is None:
            continue

        if start > poslednji:
            elementi.append(tekst[poslednji:start])
        
        nazivi = {
                    "per":"PER",
                    "loc":"LOC",
                    "org":"ORG",
                    "misc":"MISC",
                    "deriv-per":"DERIV"
                }
        elementi.append(
            (
                tekst[start:end],
                nazivi.get(ent["entity_group"], ent["entity_group"]),    
            )
        )

        poslednji = end
    if poslednji < len(tekst):
        elementi.append(tekst[poslednji:])
    annotated_text(*elementi)

@st.cache_resource
def ucitaj_model(model_path):
    return pipeline("token-classification",model=model_path,tokenizer=model_path, aggregation_strategy="simple")

    

#GLAVNI DEO APLIKACIJE
def main():
    model_path = "./sacuvani_bertic_ner_model"
    prikazi_sidebar(model_path)

    prikazi_naslov()

    if not os.path.exists(model_path):
        st.warning("🔄 Model se trenira. Aplikacija će raditi čim se trening završi.")
        
    else:
        ner_sistem = ucitaj_model(model_path)

        prikazi_primere()

        tekst = st.text_area("Unesite tekst za analizu:", key="tekst", height = 180)

        if st.button("🔎 Pokreni analizu", use_container_width=True):
            if tekst.strip() == "":
                st.warning("Unesite tekst za analizu.")
                st.stop()
            with st.spinner("🔄 Model analizira tekst..."):        
                start = time.time()
                rezultati = ner_sistem(tekst)
                trajanje = time.time() - start
                st.session_state["rezultati"] = rezultati
                st.session_state["trajanje"] = trajanje
        
        if "rezultati" in st.session_state:
            rezultati = st.session_state["rezultati"]
            trajanje = st.session_state["trajanje"]

            st.success("Analiza uspešno završena.")
            st.caption(f"⏱ Vreme analize: {trajanje:.2f} sekundi")
            st.markdown("## 🎨 Označeni tekst")
            prikazi_oznacen_tekst(tekst, rezultati)
            if not rezultati:
                st.info("Nema pronađenih entiteta")
            else:
                prikazi_statistiku(rezultati)
                prikaz = prikazi_tabelu(rezultati)
                prikazi_detaljan_prikaz(rezultati)
                preuzmi_csv(prikaz)

    st.markdown("---")
    st.caption("Seminarski rad • Obrada prirodnih jezika • Master studije • Elektronski fakultet Univerziteta u Nišu")
                
if __name__ == "__main__":
    main()           


            
