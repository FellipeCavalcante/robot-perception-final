from dataclasses import dataclass


@dataclass(frozen=True)
class PlantClass:
    source_name: str
    plant: str
    plant_name: str
    condition: str

    @property
    def name(self):
        return f"{self.plant_name} - {self.condition}"


PLANT_CLASSES = (
    PlantClass("Tomato___healthy", "tomate", "Tomate", "Saudável"),
    PlantClass("Tomato___Early_blight", "tomate", "Tomate", "Pinta-preta"),
    PlantClass("Tomato___Late_blight", "tomate", "Tomate", "Requeima"),
    PlantClass("Potato___healthy", "batata", "Batata", "Saudável"),
    PlantClass("Potato___Early_blight", "batata", "Batata", "Pinta-preta"),
    PlantClass("Potato___Late_blight", "batata", "Batata", "Requeima"),
    PlantClass("Pepper,_bell___healthy", "pimentao", "Pimentão", "Saudável"),
    PlantClass("Pepper,_bell___Bacterial_spot", "pimentao", "Pimentão", "Mancha bacteriana"),
    PlantClass("Apple___Apple_scab", "maca", "Maçã", "Sarna"),
    PlantClass("Apple___Black_rot", "maca", "Maçã", "Podridão negra"),
    PlantClass("Apple___Cedar_apple_rust", "maca", "Maçã", "Ferrugem do cedro e da macieira"),
    PlantClass("Apple___healthy", "maca", "Maçã", "Saudável"),
    PlantClass("Blueberry___healthy", "mirtilo", "Mirtilo", "Saudável"),
    PlantClass("Cherry_(including_sour)___Powdery_mildew", "cereja", "Cereja", "Oídio"),
    PlantClass("Cherry_(including_sour)___healthy", "cereja", "Cereja", "Saudável"),
    PlantClass("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "milho", "Milho", "Cercosporiose"),
    PlantClass("Corn_(maize)___Common_rust_", "milho", "Milho", "Ferrugem comum"),
    PlantClass("Corn_(maize)___Northern_Leaf_Blight", "milho", "Milho", "Helmintosporiose"),
    PlantClass("Corn_(maize)___healthy", "milho", "Milho", "Saudável"),
    PlantClass("Grape___Black_rot", "uva", "Uva", "Podridão negra"),
    PlantClass("Grape___Esca_(Black_Measles)", "uva", "Uva", "Esca"),
    PlantClass("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "uva", "Uva", "Mancha de isariopsis"),
    PlantClass("Grape___healthy", "uva", "Uva", "Saudável"),
    PlantClass("Orange___Haunglongbing_(Citrus_greening)", "laranja", "Laranja", "Greening (HLB)"),
    PlantClass("Peach___Bacterial_spot", "pessego", "Pêssego", "Mancha bacteriana"),
    PlantClass("Peach___healthy", "pessego", "Pêssego", "Saudável"),
    PlantClass("Raspberry___healthy", "framboesa", "Framboesa", "Saudável"),
    PlantClass("Soybean___healthy", "soja", "Soja", "Saudável"),
    PlantClass("Squash___Powdery_mildew", "abobora", "Abóbora", "Oídio"),
    PlantClass("Strawberry___Leaf_scorch", "morango", "Morango", "Queima das folhas"),
    PlantClass("Strawberry___healthy", "morango", "Morango", "Saudável"),
    PlantClass("Tomato___Bacterial_spot", "tomate", "Tomate", "Mancha bacteriana"),
    PlantClass("Tomato___Leaf_Mold", "tomate", "Tomate", "Mancha de cladospório"),
    PlantClass("Tomato___Septoria_leaf_spot", "tomate", "Tomate", "Septoriose"),
    PlantClass("Tomato___Spider_mites Two-spotted_spider_mite", "tomate", "Tomate", "Ácaro-rajado"),
    PlantClass("Tomato___Target_Spot", "tomate", "Tomate", "Mancha-alvo"),
    PlantClass("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "tomate", "Tomate", "Vírus do enrolamento amarelo das folhas"),
    PlantClass("Tomato___Tomato_mosaic_virus", "tomate", "Tomate", "Vírus do mosaico do tomateiro"),
)
PLANTS = tuple(dict.fromkeys(item.plant for item in PLANT_CLASSES))
CLASS_NAMES = {item.source_name: item.name for item in PLANT_CLASSES}


def class_name(name):
    return CLASS_NAMES.get(name, name)


def is_healthy_class(name):
    return class_name(name).endswith(" - Saudável")


def training_names(job):
    job["classes"] = [class_name(name) for name in job["classes"]]
    job["split_counts"] = {
        split: {class_name(name): count for name, count in counts.items()}
        for split, counts in job["split_counts"].items()
    }
    if job.get("metrics"):
        report = job["metrics"]["classification_report"]
        job["metrics"]["classification_report"] = {class_name(name): value for name, value in report.items()}
    return job
