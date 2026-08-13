import cv2 

def draw_bb(img,c1,c2,classification):
    labelt= "THREAT"
    labelnt= "NO THREAT "
    if (classification ==1.0):
            cv2.rectangle(img, c1, c2,(0,0,255), 5)
            t_size = cv2.getTextSize(labelt, cv2.FONT_HERSHEY_PLAIN, 1 , 1)[0]
            c2 = c1[0] + t_size[0] + 3, c1[1] + t_size[1] + 4
            cv2.rectangle(img,c1,c2,(0,0,255),1)
            cv2.putText(img, labelt, (c1[0], c1[1] + t_size[1] + 4), cv2.FONT_HERSHEY_PLAIN, 1, [225,255,255], 1);
    else:
        cv2.rectangle(img, c1, c2,(0,255,0), 5)
        t_size = cv2.getTextSize(labelnt, cv2.FONT_HERSHEY_PLAIN, 1 , 1)[0]
        c2 = c1[0] + t_size[0] + 3, c1[1] + t_size[1] + 4
        cv2.rectangle(img,c1,c2,(0,255,0),1)
        cv2.putText(img, labelnt, (c1[0], c1[1] + t_size[1] + 4), cv2.FONT_HERSHEY_PLAIN, 1, [225,255,255], 1);
    return img    
