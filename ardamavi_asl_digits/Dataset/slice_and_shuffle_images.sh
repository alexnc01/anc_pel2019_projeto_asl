
design_set_size=190
design_split_proportion=80

let training_size=$((design_set_size * design_split_proportion / 100))
let validation_size=$((design_set_size - training_size))


rm -rf training validation test [0-9]  # removes the training, validation and test folders, if they exist, besides the original dataset 'i' folder
tar -xaf ../Dataset_backup.tgz -C .. # recovers the original dataset 'i' folders


# creating the folders structure

mkdir training validation test  # recreate the training, validation and test folders

for f in training validation
	do
		for i in [0-9]
			do
				mkdir $f/$i  # creates a 'i' folder into 'training', 'validation' and 'test'
			done
	done

# moving files to folders. The "rest" will compose the test set.
for i in [0-9]        
    do
        for ((k=1; k<=training_size; k++))
            do
                files=($i/*)
                mv "${files[RANDOM % ${#files[@]}]}" ./training/$i/.
            done
        for ((k=1; k<=validation_size; k++))
            do
                files=($i/*)
                mv "${files[RANDOM % ${#files[@]}]}" ./validation/$i/.
            done
        mv $i test/.
    done



for f in training validation test
    do 
        echo $f
        for i in $f/[0-9]
            do ls -1 $i | wc -l
        done
    done

