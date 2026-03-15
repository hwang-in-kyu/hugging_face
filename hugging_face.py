from transformers import pipeline
import streamlit as st
from PIL import Image

# pic = pipeline("visual-question-answering", model="Salesforce/blip-vqa-base")
# ingre = pipeline("text-generation", model = "Qwen/Qwen2.5-7B-Instruct")
# en_trans = pipeline("translation", model = "Helsinki-NLP/opus-mt-ko-en")
# ko_trans = pipeline("translation", model="facebook/nllb-200-distilled-600M")

@st.cache_resource       # 쓰는 이유 : 페이지를 새로고침 하거나 버튼 하나만 눌러도 다시 Qwen의 데이터를 처음부터 가져와서 속도가 저하된다. 이거 이후에는 함수가 와야한다.
def load_model() :
    pic_visual = pipeline("visual-question-answering", model="Salesforce/blip-vqa-base")
    make_food = pipeline("text-generation", model = "Qwen/Qwen2.5-7B-Instruct")
    en_translation = pipeline("translation", model = "Helsinki-NLP/opus-mt-ko-en")
    ko_translation = pipeline("translation", model="facebook/nllb-200-distilled-600M")
    return pic_visual, make_food, en_translation, ko_translation

pic, ingre, en_trans, ko_trans = load_model()


# UI 구성
st.title("내가 그린 그림으로 요리를 만들어 보기.")
upload_file = st.file_uploader("재료를 그린 그림을 올려주세요", type=["jpg", "png"])

if upload_file :
    img = Image.open(upload_file)
    st.image(img, caption="엄청난 그림 실력이군요")

    if st.button("안성재 셰프가 추천하는 레시피") :
        # 질문 번역 (한국어 -> 영어)
        en_ingredient = en_trans("음식 재료로 어떤 걸 그렸어?")
        ingredient_question = en_ingredient[0]["translation_text"]

        # 그림에서 재료 추출 (VQA)
        ingredient_pic = pic(img, ingredient_question)
        ingredient_answer = ingredient_pic[0]["answer"]

        # 추출된 재료 번역 (영어 -> 한국어)
        ko_ingredient = ko_trans(ingredient_answer, src_lang = "eng_Latn" ,tgt_lang="kor_Hang")

        st.success(f"분석된 재료 : {ko_ingredient[0]['translation_text']}")

        prompt = f"당신은 안성재 셰프입니다. 재료 '{ingredient_answer}'를 활용해서 아주 까다롭고 완벽한 레시피를 한국어로 작성해주세요. 채소의 익힘 정도가 중요합니다."
            
        recipe = ingre(prompt, max_new_tokens=1024, do_sample=True, temperature=0.7)
        
        st.divider()
        st.subheader("📝 안성재 셰프의 레시피")
        st.write(recipe[0]['generated_text'])