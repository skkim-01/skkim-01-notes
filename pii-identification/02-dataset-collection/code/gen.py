import random
from korean_name_generator import namer
import string

# 랜덤 이메일 생성
def generate_random_email() -> str:
    # 사용할 수 있는 특수문자 리스트
    special_chars = "-_."

    # 이메일 아이디 생성: 영문자, 숫자, 특수문자 포함, 5자리에서 20자리
    email_length = random.randint(5, 20)
    email_id = ''.join(random.choices(string.ascii_letters + string.digits + special_chars, k=email_length))

    # 도메인 리스트
    domains = [
        "naver.com",
        "google.com",
        "aws.com",
        "yahoo.com",
        "hotmail.com",
        "outlook.com",
        "protonmail.com",
        "icloud.com",
        "mail.com",
    ]

    # 무작위로 도메인 선택
    domain = random.choice(domains)

    # 이메일 주소 생성
    email = f"{email_id}@{domain}"
    return email

# ------------------------- 랜덤 전화번호 생성
def generate_phone_number() -> str:
    # 전화번호 앞자리 리스트
    prefixes = ["010", "070", "02", "031", "032", "033", "041", "042", "043", "051", "052", "053", "054", "055", "061", "062", "063", "064"]

    # 전화번호 생성
    prefix = random.choice(prefixes)
    if prefix == "010" or prefix == "070":
        second_part = "{:04}".format(random.randint(0, 9999))
        third_part = "{:04}".format(random.randint(0, 9999))
    else:
        second_part = "{:03}".format(random.randint(0, 999))
        third_part = "{:04}".format(random.randint(0, 9999))

    # 국가번호 포함 여부 결정 (10% 확률로 포함)
    include_country_code = random.choices([False, True], weights=[90, 10], k=1)[0]

    # 전화번호 표기 방법
    separators = ["-", ".", " ", "", ")"]
    separator = random.choice(separators)

    if separator == ")":
        phone_number = f"{prefix}{separator}{second_part}{third_part}"
    else:
        phone_number = f"{prefix}{separator}{second_part}{separator}{third_part}"

    if include_country_code:
        country_code_format = random.choice([
            f"+82) {phone_number}",
            f"+82. {phone_number.replace(' ', ' ')}"
        ])
        return country_code_format
    else:
        return phone_number


SOURCE_TEXT = "source_text"
TARGET_TEXT = "target_text"
MASK = "[MASK]"

# start with female
bGender = False
def _generate_name() -> str:
    return namer.generate(not bGender)

# ------------ single name ------------
single_name_text_forms = [
    "안녕하세요 %s님, 오늘 회의는 3시입니다.",
    "안녕하세요 %s님, 이번 프로젝트 진행 상황을 업데이트 부탁드립니다.",
    "%s님, 오늘의 작업 보고서를 작성해 주세요.",
    "안녕하세요 %s님, 내일 회의 자료 준비 부탁드립니다.",
    "안녕하세요 %s님, 금일 업무 계획을 확인해 주세요.",
    "%s님, 오늘 고객 미팅이 있습니다.",
    "안녕하세요 %s님, 이번 주말에 팀 빌딩 이벤트가 있습니다.",
    "%s님, 이번 달 성과 리뷰 일정을 확인해 주세요.",
    "안녕하세요 %s님, 새로운 팀원이 합류했습니다.",
    "%s님, 내일 아침 10시에 발표 준비 부탁드립니다.",
]
def generate_single_name_sentence() -> dict:
    form = random.choice(single_name_text_forms)  # 랜덤으로 하나의 form 선택
    retv = {}
    retv[SOURCE_TEXT] = form % _generate_name()
    retv[TARGET_TEXT] = form % MASK
    return retv

double_name_text_forms = [
    "%s님, %s님께서 미팅 일정을 확인해달라고 요청하셨습니다.",
    "%s님과 %s님께 감사의 말씀을 전합니다.",
    "안녕하세요 %s님. %s님께서 요청하신 자료를 보내드립니다.",
    "%s님, %s님과의 협업을 기대하고 있습니다.",
    "%s님, %s님께서 새로운 프로젝트에 대해 논의하고 싶어하십니다.",
    "안녕하세요 %s님. %s님께서 제안서를 검토해달라고 부탁하셨습니다.",
    "%s님과 %s님 모두 이번 행사에 초대합니다.",
    "안녕하세요 %s님. %s님께서 남긴 메시지가 있습니다.",
    "%s님, %s님과의 회의가 곧 시작됩니다.",
    "안녕하세요 %s님. %s님과 함께 일하게 되어 기쁩니다.",
    "%s님, %s님께서 보내신 이메일을 확인해 주세요.",
    "%s님과 %s님께서 참석하실 예정입니다.",
    "안녕하세요 %s님. %s님과의 통화 내용을 전달드립니다.",
    "%s님, %s님과의 회의록을 공유드립니다.",
    "안녕하세요 %s님. %s님과의 인터뷰 일정입니다.",
    "%s님, %s님께서 회의실 예약을 요청하셨습니다.",
    "안녕하세요 %s님. %s님께서 보낸 파일을 확인해 주세요.",
    "%s님과 %s님께서 함께 참여할 예정입니다.",
    "안녕하세요 %s님. %s님과의 미팅 시간이 변경되었습니다."
]

# ------------ double name ------------
def generate_double_name_sentence() -> dict:
    form = random.choice(double_name_text_forms)  # 랜덤으로 하나의 form 선택
    name1 = _generate_name()
    name2 = _generate_name()

    retv = {}
    retv[SOURCE_TEXT] = form % (name1, name2)
    retv[TARGET_TEXT] = form % (MASK, MASK)
    return retv

single_name_with_phone_forms = [
    "Name: %s\nPhone: %s",
    "Contact Person: %s\nPhone Number: %s",
    "%s의 연락처는 %s입니다.",
    "연락처 정보\n이름: %s\n전화번호: %s",
    "전화문의는 %s님 (%s)에게 부탁드립니다.",
    "담당자: %s\n전화번호: %s",
    "%s님의 전화번호는 %s입니다.",
    "문의사항이 있으시면 %s님께 연락해주세요: %s",
    "%s님\n연락처: %s",
    "고객 지원 담당: %s\n연락처: %s",
    "안녕하세요, %s님! 당신의 연락처는 %s입니다.",
    "%s님에게 연락하시려면 %s로 전화주세요.",
    "%s님과 통화하시려면 %s로 전화해주세요.",
    "문의사항은 %s님에게 전화주세요: %s",
    "%s님의 고객센터 전화번호는 %s입니다.",
    "안녕하세요 %s님! 귀하의 전화번호는 %s입니다.",
    "%s님의 직통 전화번호는 %s입니다.",
    "연락처: %s (%s)",
    "%s님의 새로운 연락처는 %s입니다.",
    "%s님께 전화주시려면 %s로 연락해주세요."
]

def generate_single_name_with_phone() -> dict:
    form = random.choice(single_name_with_phone_forms)  # 랜덤으로 하나의 form 선택
    name = _generate_name()
    phone = generate_phone_number()

    retv = {}
    retv[SOURCE_TEXT] = form % (name, phone)
    retv[TARGET_TEXT] = form % (MASK, MASK)
    return retv



# AWS
aws_resources= [
    "EC2",
    "RDS",
    "S3",
    "Lambda",
    "DynamoDB",
    "ECS",
    "EKS",
    "CloudFormation",
    "CloudFront",
    "IAM",
    "SNS",
    "SQS",
    "Kinesis",
    "Redshift",
    "ElastiCache",
    "Route53",
    "VPC",
    "Direct Connect",
    "Elastic Beanstalk",
    "Glue",
    "Athena",
    "CloudWatch",
    "Cognito",
    "Step Functions",
    "Secrets Manager",
    "Systems Manager",
    "AppFlow",
    "AppRunner",
    "AppStream",
    "Auto Scaling",
    "Backup",
    "Batch",
    "Budgets",
    "Certificate Manager",
    "CloudHSM",
    "CloudTrail",
    "CodeArtifact",
    "CodeBuild",
    "CodeCommit",
    "CodeDeploy",
    "CodePipeline",
    "CodeStar",
    "Comprehend",
    "Config",
    "Cost Explorer",
    "Data Pipeline",
    "DataSync",
    "Database Migration Service",
    "Device Farm",
    "Direct Connect",
    "DocumentDB",
    "Elastic File System",
    "Elastic Transcoder",
    "Elasticache",
    "EventBridge",
    "Fargate",
    "Firehose",
    "Forecast",
    "Fraud Detector",
    "FSx",
    "GameLift",
    "GuardDuty",
    "Health",
    "Inspector",
    "IoT Core",
    "Kendra",
    "Key Management Service",
    "Lake Formation",
    "Lex",
    "Lightsail",
    "Macie",
    "Managed Blockchain",
    "MediaConnect",
    "MediaConvert",
    "MediaLive",
    "MediaPackage",
    "MediaStore",
    "MediaTailor",
    "Migration Hub",
    "Mobile Hub",
    "MQ",
    "Neptune",
    "OpsWorks",
    "Organizations",
    "Outposts",
    "Personalize",
    "Pinpoint",
    "Polly",
    "QLDB",
    "QuickSight",
    "Rekognition",
    "Resilience Hub",
    "Resource Access Manager",
    "Resource Groups",
    "RoboMaker",
    "Route 53 Resolver",
    "SageMaker",
    "Savings Plans",
    "Schemas",
    "Security Hub",
    "Service Catalog",
    "Service Quotas",
    "Shield",
    "Simple Email Service",
    "Single Sign-On",
    "Snowball",
    "Step Functions",
    "Storage Gateway",
    "Support",
    "Textract",
    "Timestream",
    "Transcribe",
    "Transfer Family",
    "Translate",
    "Trusted Advisor",
    "WAF",
    "Well-Architected Tool",
    "WorkDocs",
    "WorkLink",
    "WorkMail",
    "WorkSpaces",
    "X-Ray"
]

name_with_aws_forms = [
    "%s님, AWS %s 리소스의 이번 달 비용을 알 수 있을까요?",
    "%s님, %s 인스턴스를 확인해 주시겠어요?",
    "%s님, %s 서비스의 상태 업데이트를 제공해 주실 수 있나요?",
    "안녕하세요 %s님, %s에 할당된 리소스가 충분한가요?",
    "안녕 %s님, 우리 %s의 현재 사용량은 어떻게 되나요?",
    "%s님, %s 용량을 늘릴 수 있나요?",
    "안녕하세요 %s님, %s 설정을 검토해야 합니다.",
    "%s님, %s 백업이 제대로 예약되어 있나요?",
    "안녕 %s님, %s의 보안 설정을 확인해 주시겠어요?",
    "%s님, 우리 %s의 성능은 어떤가요?",
    "%s님, %s 대시보드에 알림이 있나요?",
    "%s님, %s 인스턴스를 모니터링 해주세요.",
    "%s님, %s에 대한 로그를 분석해 주세요.",
    "안녕하세요 %s님, %s의 비용 최적화 방안을 제안해 주세요.",
    "%s님, %s의 접근 권한을 검토해 주세요.",
    "안녕하세요 %s님, %s의 사용량을 보고해 주세요.",
    "%s님, %s의 문제를 해결해 주세요.",
    "%s님, %s에 대한 새로운 정책을 적용해 주세요.",
]

def generate_name_with_aws_question() -> dict:
    form = random.choice(name_with_aws_forms)  # 랜덤으로 하나의 form 선택
    name = _generate_name()
    aws_resource = random.choice(aws_resources)

    retv = {}
    retv[SOURCE_TEXT] = form % (name, aws_resource)
    retv[TARGET_TEXT] = form % (MASK, MASK)
    return retv

# NAME + EMAIL
name_withe_mail_form = [
    "보낸 사람: %s <%s>",
    "참조: %s <%s>",
    "수신: %s <%s>",
]

def generate_name_with_email() -> dict:
    form = random.choice(name_withe_mail_form)
    name = _generate_name()
    email = generate_random_email()

    retv = {}
    retv[SOURCE_TEXT] = form % (name, email)
    retv[TARGET_TEXT] = form % (MASK, MASK)
    return retv


# -------------------- main
import json

def test():
    print(generate_single_name_sentence())
    print(generate_double_name_sentence())
    print(generate_single_name_with_phone())
    print(generate_name_with_aws_question())
    print(generate_name_with_email())


def dump():
    strFile = 'dump.jsonl'

    with open(strFile, 'w', encoding='utf-8') as outfile:
        for i in range (1, 100000):
            o = generate_single_name_sentence()
            outfile.write(json.dumps(o, ensure_ascii=False) + '\n')

        for i in range (1, 100000):
            o = generate_double_name_sentence()
            outfile.write(json.dumps(o, ensure_ascii=False) + '\n')

        for i in range (1, 100000):
            o = generate_single_name_with_phone()
            outfile.write(json.dumps(o, ensure_ascii=False) + '\n')

        for i in range (1, 100000):
            o = generate_name_with_aws_question()
            outfile.write(json.dumps(o, ensure_ascii=False) + '\n')

        for i in range (1, 100):
            o = generate_name_with_email()
            outfile.write(json.dumps(o, ensure_ascii=False) + '\n')
#test()
dump()
